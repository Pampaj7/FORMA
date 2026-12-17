#!/usr/bin/env python3
"""DIAGNOSIS/ORACLE (POST HOC, DESCRIPTIVE, DIAGNOSTIC): decomposition of the gap of FORMA from Single FR on Ava-256 into
c (shape/size weight) and the size head. The "oracle" readings use Ava itself: they do NOT replace any number of the
paper.

    experiments/run.sh experiments/runs/evidence/posthoc/decomp_diag/dd.py heldout                       (dd.sbatch heldout; SYNTHETIC GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/decomp_diag/dd.py run --workers 32 (dd.sbatch run; READS THE GT, Ava included)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/decomp_diag/dd.py report         (results.md and rows.tex from the CSVs)

``heldout`` (separate process: ``fact_calib`` needs the trainer's ``common``, ``ma`` the experiments/baselines one): on the 297.000
pairs of ``fact_calib.calib_one`` (``single_fr/sf.pairs``) for Compact s1 and s2, d_P = ||u_i - u_j|| x dp_per_unit
(``factorized_calibration.csv``) and d_SR = GT-SR x dP_per_unit (``c3f/gt_sr.json``): ``composition_mech/cm.by_domain``
(c = k, 1/c, LS slope through the origin of d_P on d_SR, median of the ratio; all and per domain bfm/ict/gnm), c
recomputed = csv. Open and DGCNN-Open: 1/c and 1/c per domain from the calibration jsons (``me_calib``, 7.474 pairs;
no saved pairs, hence no LS slope). Units: d_P (delta = 0,244 per unit of ||u||) and d_SR are
Procrustes distances between pre-shapes at centroid size 1 (``units`` of the jsons), the ratio is dimensionless.

``run`` (nocrop rows, replicas and seed of ``ma.load``; Spearman ``fm.replicas``; agreement ``ma.Pair`` / ``ma.boot``):
  * 3. development (HIFI3D, FaceScape, FaceVerse, FV neutral, FaMoS): Spearman FR and SR of ``ctrlfr_s*|z`` and
    ``factorized_s*|shape`` (the columns of ``full_matrix``), paired differences Single FR - d_P per seed;
  * Ava-256: columns of ``ma.ava_view`` (Compact s1/s2, Open) + DGCNN-Open s1 (embeddings of ``dgcnn_open/ava/embed``,
    c from ``calib_e230.json``, as ``dg_ma.ava_view``) + Single FR (``sf.add_ava``). Per model: 1a ``cm.shape_shrink``
    (d_P / d_SR: per-pair median, ratio of the medians, slope through the origin); 1b oracle c = median(d_SR) /
    median(d_P) on the nocrop rows of Ava (the ``calib_one`` rule; CI from the per-replica weighted medians); 1c d_F
    with c = c_synth x 2^t, t at 21 points from -1 to 1 (0,5x .. 2x, log scale; t = 0 is the synthetic c), Spearman with CI
    at each point, point MdAE at each point, c of the Spearman maximum with CI (argmax per replica); 2a size
    head per nocrop mesh against the FR centroid size (median S_pred/S_true, OLS slope, RMS ratio
    dS_pred/dS over the pairs, MAE / MdAE / bias in mm, as ``composition_mech``); 2b d_F with the TRUE size (same
    grid; the oracle c with the true size is the same: the rule does not use S); 2c gap from Single FR (Compact sN
    against ``ctrlfr_sN``): Spearman FR and MdAE, differences on the same replicas for the variants synthetic / oracle c /
    true size / both, closed share and interaction; 2d controls (internal review, objections on <commit>): |S_i - S_j| with the
    true size and with the predicted one, d_F with true size and true SR (identity, ~1), d_F with predicted size and true SR,
    paired differences, per-pair Spearman against |true dS|; 2e ridge z of Single FR -> true S (``ridge``, lambda
    chosen a posteriori leave-one-domain-out on development, evaluated on Ava). Full agreement (ma.STATS with CI) for synthetic c, oracle c and c
    of the maximum, with both sizes, and for Single FR (d = c ||z||, c from ``single_fr/calib.json``).
Controls before writing the CSVs (otherwise only controls.json): Spearman FR of d_F (synthetic c, predicted size) and SR
of d_P against the sources (<= 1e-12); MdAE etc. against ``posthoc/mm_agreement/agreement.csv`` and Single FR against
``single_fr/agreement.csv`` (relative 1e-8); size head against ``mm_agreement/size.csv``; recomputed d_F =
``form_cal``; development against ``full_matrix/spearman.csv`` (<= 1e-12). No writes outside this folder.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
EV = REPO / "experiments/runs/evidence"
SF_DIR, CM_DIR = THIS.parent / "single_fr", THIS.parent / "composition_mech"
LAB = "DIAGNOSI/ORACOLO"
COMPACT = ("factorized_s1234", "factorized_s2345")
DG = "dgcnnopen_s1234"
MODELS = {"factorized_s1234": "FORMA-Compact s1", "factorized_s2345": "FORMA-Compact s2", "massive_open": "FORMA-Open",
          DG: "FORMA-DGCNN-Open s1"}
SFR = {"factorized_s1234": "ctrlfr_s1234", "factorized_s2345": "ctrlfr_s2345"}      # Single FR of the same seed
DG_EMB = EV / "dgcnn_open/ava/embed" / DG / "embed.json"
DG_RUN = REPO / "experiments/runs/massive_release/release_open_dgcnn_geom"
OPEN_CAL = {"massive_open": EV / "massive_eval/calib/open.json", DG: DG_RUN / "dev_eval_native/calib_e230.json"}
GRID = 2.0 ** np.linspace(-1.0, 1.0, 21)                 # factors of c: 0,5x .. 2x on a log scale; GRID[10] = 1 exactly
G1 = "g10"
LAMS = tuple(10.0 ** np.arange(-1, 7))                # lambda grid of the ridge z -> S (0,1 .. 1e6)
VARIANTS = {"sintetico": ("pred", G1), "c_oracolo": ("pred", "cor"), "taglia_vera": ("vera", G1),
            "entrambe": ("vera", "cor")}
DEV = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
SRC_DG = EV / "dgcnn_open/ava/s1234/spearman.csv"
TOL, TOL_REL = 1e-12, 1e-8


def out(name: str) -> Path:
    return THIS / name


def write(path: Path, text: str) -> None:
    """Atomic write: temporary file, then rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_csv(path: Path, df) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------- heldout

def heldout() -> None:
    sys.path[:0] = [str(REPO / "v3_work/trainer/tools"), str(SF_DIR), str(CM_DIR)]
    import fact_calib as fc
    from common import domain_of                    # v3_work/trainer/common.py (fact_calib puts it on the path)
    import cm
    import sf
    G, gpos, dpu_gt = fc.gt_sr()
    unit = json.loads(fc.GT_SR.with_suffix(".json").read_text())["units"]
    if "Procrustes" not in unit:
        raise SystemExit(f"GT SR held-out in {unit}")
    ref = fc.load()
    res = {"label": LAB, "unita_dSR": unit, "dP_per_unit_gt": dpu_gt,
           "definition": "Compact: pairs of fact_calib.calib_one, cm.by_domain (k = c = median d_SR / median d_P, "
                          "uno_su_k = 1/c, LS slope through the origin of d_P on d_SR, median of the per-pair ratio); "
                          "Open and DGCNN-Open: 1/c from the me_calib jsons (no saved pairs)"}
    for key in COMPACT:
        Z, subj, topo, ck = sf.held(fc.OUT_EMB / key / "embeddings.npz")
        if ck.resolve() != Path(ref[key]["checkpoint"]).resolve():
            raise SystemExit(f"{key}: held-out embeddings of {ck}")
        i, j, dom, g = sf.pairs(subj, topo, gpos, domain_of)
        dpu = ref[key]["dp_per_unit"]
        t = G[g[i], g[j]].astype(np.float64) * dpu_gt
        m = np.linalg.norm(Z[i, 1:] - Z[j, 1:], axis=1) * dpu
        r = cm.by_domain(t, m, t, m, dom[i], np.ones(len(i), bool))
        for d in r.values():
            d.pop("alpha")                          # alpha = 1/k here (FR passed = d_P): not needed
        if len(i) != ref[key]["n_pairs"] or abs(r["tutti"]["k"] - ref[key]["c_median"]) > TOL:
            raise SystemExit(f"{key}: c {r['tutti']['k']} / {len(i)} pairs against the csv {ref[key]}")
        res[key] = {"checkpoint": str(ck), "dp_per_unit_modello": dpu, "c_csv": ref[key]["c_median"],
                    "mediana_dP": float(np.median(m)), "mediana_dSR": float(np.median(t)), **r}
        print(f"[dd] {LAB} heldout {key}: 1/c {r['tutti']['uno_su_k']:.4f}, LS slope "
              f"{r['tutti']['pendenza_LS_dP_su_dPgt']:.4f}", flush=True)
    for key, p in OPEN_CAL.items():
        j_ = json.loads(p.read_text())
        doms = [d for d in ("gnm", "ict", "flame2023") if f"c_median_{d}" in j_]
        res[key] = {"fonte": str(p.relative_to(REPO)), "checkpoint": j_["checkpoint"], "n_pairs": j_["n_pairs"],
                    "mediana_dP": j_["median_dP_model"], "mediana_dSR": j_["median_dP_gt"],
                    "tutti": {"k": j_["c_median"], "uno_su_k": 1 / j_["c_median"], "n": j_["n_pairs"]},
                    **{d: {"k": j_[f"c_median_{d}"], "uno_su_k": 1 / j_[f"c_median_{d}"], "n": j_[f"n_pairs_{d}"]}
                       for d in doms}}
    write(out("heldout.json"), json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- run

_B: dict = {}           # columns for the bootstraps (fork)


def _boot(c: str) -> np.ndarray:
    import ma
    return ma.boot(ma.Pair(_B["cols"][c], _B["y"]), _B["a"], _B["b"], _B["cnt"])


def d_f(Sa, Sb, cdP):
    return np.sqrt((Sa - Sb) ** 2 + Sa * Sb * cdP ** 2)


def add_dgcnn(X: dict, fp) -> dict:
    """DGCNN-Open s1 on Ava as ``dg_ma.ava_view`` (embeddings of ava_embed.py --open, c from calib_e230.json)."""
    import conf_eval as ce                          # experiments/ava256 on the path via ma.ava_view
    e, cal = json.loads(DG_EMB.read_text()), json.loads(OPEN_CAL[DG].read_text())
    Z, ck = ce.embeddings(Path(e["npz"]), SimpleNamespace(keys=X["keys"]))
    if Path(ck).resolve() != Path(cal["checkpoint"]).resolve() or not np.isfinite(Z).all():
        raise SystemExit(f"{DG}: checkpoint {ck} or non-finite embeddings")
    c = float(cal["c_median"])
    for k, d in fp.distances(Z, X["ia"], X["ib"], ck, (c, c)).items():
        if k in ("form_cal", "form", "shape", "Sa", "Sb"):
            X["cols"][f"{DG}|{k}"] = d
    X["mesh"]["S"][DG] = np.exp(Z[:, 0])
    X["ctrl"][f"{DG}|c"] = c
    return {"embeddings": e["npz"], "checkpoint": str(ck), "c": c}


def size_stats(bz: dict, S_mesh: np.ndarray, M: dict, cnt, W: list, ia, ib) -> list:
    """2a: S per nocrop mesh against the FR centroid size (as cm.run and ma.run_view), RMS ratio over the pairs."""
    import cm
    import ma
    sel = (M["topo"] != "crop") & np.isfinite(S_mesh)
    xs, ys, sub = M["S_ref"][sel], S_mesh[sel], M["subj"][sel]
    Wm = [c_[sub].astype(np.float64) for c_ in cnt]

    def ols(w):
        mx, my = w @ xs / w.sum(), w @ ys / w.sum()
        return (w @ ((xs - mx) * (ys - my))) / (w @ ((xs - mx) ** 2))
    dSp2, dS2 = (S_mesh[ia] - S_mesh[ib]) ** 2, (M["S_ref"][ia] - M["S_ref"][ib]) ** 2
    bz = {**bz, "n_mesh": int(sel.sum())}
    out = [cm.rec(bz, nm, x) for nm, x in (
        ("S_pred/S_vero mediana", cm.boot_med(ys / xs, Wm)),
        ("S_pred~S_vero pendenza OLS", np.asarray([ols(w) for w in Wm])),
        ("rapporto RMS dS_pred/dS (coppie)", np.sqrt(np.asarray([(w @ dSp2) / (w @ dS2) for w in W]))))]
    Vs = ma.boot(ma.Pair(ys, xs), sub, None, cnt)
    return out + [{**{k: v for k, v in r.items() if k != "stat"}, "grandezza": r["stat"]}
                  for r in ma.records(Vs, bz, keep=("mae", "mdae", "bias_med", "mdre_pct", "ccc", "pearson", "y_med"))]


def ridge(ns: dict, X: dict, cnt, W: list, ia, ib, base: dict, ctrl: dict) -> tuple[list, list]:
    """Direct test of H2: ridge from the Single FR z to the true S (FR centroid size), trained on the nocrop meshes of
    development (HIFI3D, FaceScape, FaceVerse: embeddings of ``full_matrix``), lambda chosen A POSTERIORI leave-one-domain-out
    (Pearson within the held-out domain, mean over the 3), z standardized on the training set; evaluated on Ava (nocrop meshes,
    ``size_stats``, per-subject CI). Rows of ridge.csv and of size.csv (chosen lambda)."""
    import conf_eval as ce
    import sf
    fm, fp = ns["fm"], ns["fp"]
    blmm, M, R, Sz = fm.blmm, X["mesh"], [], []
    for s in SFR.values():
        v = "ctrlfr" + ("" if s.endswith("1234") else "s2345")
        e = json.loads((SF_DIR / "embed/ava" / s / "embed.json").read_text())
        Za, ck = ce.embeddings(Path(e["npz"]), SimpleNamespace(keys=X["keys"]))
        dev = []
        for view, dom in sf.DEV_FORM.items():
            orc = fp.oracle_S(blmm.VIEWS[view]["gt"])
            with np.load(fp.embeddings(dom, v, "072"), allow_pickle=True) as z:
                Zd, su, to = np.asarray(z["Z"], np.float64), [str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]
                if Path(str(z["checkpoint"])).resolve() != Path(ck).resolve():
                    raise SystemExit(f"{s} {view}: checkpoint different from the Ava one")
            ok = np.asarray([t != "crop" for t in to])
            dev.append((view, Zd[ok], np.asarray([orc[u] for u, k in zip(su, ok) if k])))
        ctrl[f"ridge|{s}"] = {v_: int(len(S_)) for v_, _, S_ in dev}

        def fit(Z, S_, lam):
            mu, sd = Z.mean(0), Z.std(0) + 1e-8
            Zs = (Z - mu) / sd
            w = np.linalg.solve(Zs.T @ Zs + lam * np.eye(Z.shape[1]), Zs.T @ (S_ - S_.mean()))
            return lambda Q: ((Q - mu) / sd) @ w + S_.mean()
        lodo = {}
        for lam in LAMS:
            lodo[lam] = {}
            for k, (view, Zd, Sd) in enumerate(dev):
                f_ = fit(np.concatenate([q[1] for j, q in enumerate(dev) if j != k]),
                         np.concatenate([q[2] for j, q in enumerate(dev) if j != k]), lam)
                lodo[lam][view] = float(np.corrcoef(f_(Zd), Sd)[0, 1])
        best = max(LAMS, key=lambda lam: np.mean(list(lodo[lam].values())))
        nocrop = M["topo"] != "crop"
        for lam in LAMS:
            pred = np.full(len(Za), np.nan)
            pred[nocrop] = fit(np.concatenate([q[1] for q in dev]), np.concatenate([q[2] for q in dev]), lam)(Za[nocrop])
            rb = {**base, "colonna": s, "lambda": lam, "scelto": bool(lam == best),
                  "griglia_bordo": bool(lam == best and lam in (LAMS[0], LAMS[-1]))}
            R += [{**rb, "grandezza": f"LODO pearson {view}", "valore": r_, "lo": np.nan, "hi": np.nan}
                  for view, r_ in lodo[lam].items()]
            R.append({**rb, "grandezza": "LODO pearson media", "valore": float(np.mean(list(lodo[lam].values()))),
                      "lo": np.nan, "hi": np.nan})
            st = size_stats({**base, "modello": f"ridge z->S {s}", "colonna": f"{s}|ridge"}, pred, M, cnt, W, ia, ib)
            R += [{**rb, **{k: r_[k] for k in ("grandezza", "valore", "lo", "hi")}} for r_ in st]
            if lam == best:
                Sz += [{**r_, "lambda": lam} for r_ in st]
        print(f"[dd] {LAB} ridge {s}: lambda {best:g}, LODO {lodo[best]}", flush=True)
    return R, Sz


def rel_dev(M, a: str, b: str) -> float:
    d = np.abs(M[a].to_numpy() - M[b].to_numpy())
    return float((d / np.fmax(1.0, np.abs(M[b].to_numpy()))).max())


def dev_sr(ns: dict, workers: int, S: list, ctrl: dict) -> None:
    """3. Spearman FR and SR of Single FR and d_P on the development domains, paired differences, check against full_matrix."""
    import ma
    import pandas as pd
    fm = ns["fm"]
    src = pd.read_csv(ma.SRC["fm"], dtype={"perturbazione": str})
    src = src[(src["passo"] == "common") & (src["insieme_righe"] == "nocrop")]
    for v in DEV:
        X = ma.load(v, ns)
        rows = X["rows"]
        cols = {c: X["cols"][c][rows] for p in COMPACT for c in (f"{SFR[p]}|z", f"{p}|shape")}
        V = fm.replicas(cols, {"fr": X["gt"][rows], "sr": X["gt_sr"][rows]}, X["sa"][rows], X["sb"][rows],
                        X["counts"], {("nocrop", "-"): np.arange(len(rows))}, list(cols), workers)[:, 0]
        dev = sr_records(S, v, V, list(cols), X["seed"], len(rows), src[src["dominio"] == v])
        ctrl[f"sviluppo|{v}"] = {"n_righe": int(len(rows)), "seme": X["seed"], "max_abs_vs_full_matrix": dev}
        print(f"[dd] {LAB} {v}: {ctrl[f'sviluppo|{v}']}", flush=True)
        del X


def sr_records(S: list, v: str, V: np.ndarray, names: list, seed: int, n: int, src) -> float:
    """Rows of sr.csv (values and differences Single FR - d_P per seed); maximum deviation against ``src`` (None = Ava)."""
    import ma
    mi = {c: k for k, c in enumerate(names)}
    dev = 0.0
    base = {"label": LAB, "dominio": v, "n_righe": n, "seme": seed}
    for gi, gt in enumerate(("fr", "sr")):
        for c in names:
            x = V[:, gi, mi[c]]
            lo, hi = ma.ci(x)
            S.append({**base, "tipo": "valore", "gt": gt, "colonna": c, "rho": float(x[0]), "lo": lo, "hi": hi})
            if src is not None:
                q = src[(src["colonna"] == c) & (src["gt"] == gt)]
                if len(q) != 1:
                    raise SystemExit(f"{v} {c} {gt}: {len(q)} rows in full_matrix")
                q = q.iloc[0]
                dev = max(dev, abs(x[0] - q["rho"]), abs(lo - q["ic_lo"]), abs(hi - q["ic_hi"]))
        for p in COMPACT:
            a_, b_ = f"{SFR[p]}|z", f"{p}|shape"
            if a_ in mi and b_ in mi:
                d = V[:, gi, mi[a_]] - V[:, gi, mi[b_]]
                lo, hi = ma.ci(d)
                S.append({**base, "tipo": "delta", "gt": gt, "colonna": f"{a_} - {b_}", "rho": float(d[0]), "lo": lo,
                          "hi": hi})
    return float(dev)


def run(workers: int) -> None:
    import pandas as pd
    sys.path[:0] = [str(REPO / "experiments/mm_agreement"), str(REPO / "experiments/cross_discretization"), str(SF_DIR), str(CM_DIR)]
    import ma
    import cd_eval as cd
    import cm
    import sf
    ma.selftest()
    cd.COLS.extend(c for c in (f"{p}|z" for p in sf.CTRL) if c not in cd.COLS)     # ctrlfr columns of fact_paired
    ns = ma.setup()
    fm, fp = ns["fm"], ns["fp"]
    held = json.loads(out("heldout.json").read_text())
    c_sfr = {p: json.loads((SF_DIR / "calib.json").read_text())[p]["c_median"] for p in sf.CTRL}
    ctrl = {"label": LAB, "stamp": ma.stamp(), "c_single_fr": c_sfr}
    SRr: list = []
    dev_sr(ns, workers, SRr, ctrl)
    # ---------------------------------------------------------------- Ava-256
    X = ma.load("ava256", ns)
    ctrl["ava_single_fr"] = sf.add_ava(X, fp)
    ctrl["ava_dgcnn"] = add_dgcnn(X, fp)
    import conf_common as cc                        # on sys.path via ma.ava_view
    sj = json.loads(cc.rp(cc.load(ma.AVA_SPEC)["gt"]["sr"]).with_suffix(".json").read_text())
    if sj.get("gt") != "sr" or "Procrustes" not in sj.get("units", ""):
        raise SystemExit(f"Ava SR GT: {sj}")
    dpu_sr = float(sj["dP_per_unit"])
    rows, cnt, M = X["rows"], X["counts"], X["mesh"]
    a, b, y = X["sa"][rows], X["sb"][rows], X["gt"][rows]
    ia, ib = X["ia"][rows], X["ib"][rows]
    sr = X["gt_sr"][rows] * dpu_sr
    W = [c_[a] * c_[b] for c_ in cnt]
    St_a, St_b = M["S_ref"][ia], M["S_ref"][ib]
    base = {"label": LAB, "dominio": "ava256", "seme": X["seed"], "n_righe": int(len(rows))}
    ctrl.update(ava_n_righe=int(len(rows)), ava_seme=X["seed"], dP_per_unit_sr_ava=dpu_sr, unita_sr_ava=sj["units"])
    cols, meta, c0, cor, Sh, Sz, Cor = {}, {}, {}, {}, [], [], []
    for p, lab in MODELS.items():
        c0[p] = float(X["ctrl"][f"{p}|c"])
        dP = X["cols"][f"{p}|shape"][rows]
        Sa, Sb = X["cols"][f"{p}|Sa"][rows], X["cols"][f"{p}|Sb"][rows]
        if not (np.isfinite(dP).all() and np.isfinite(Sa).all() and np.isfinite(Sb).all()):
            raise SystemExit(f"{p}: non-finite d_P or S on the nocrop rows")
        # 1b. oracle c: the calib_one rule (ratio of the medians) on the Ava rows; does not use S
        cor[p] = float(np.median(sr) / np.median(dP))
        cr = 1.0 / (cm.boot_med(dP, W) / cm.boot_med(sr, W))
        lo, hi = ma.ci(cr)
        Cor.append({**base, "modello": lab, "colonna": p, "c_sintetica": c0[p], "c_oracolo": cor[p],
                    "c_oracolo_wmed": float(cr[0]), "lo": lo, "hi": hi, "rapporto_c_oracolo_su_sintetica": cor[p] / c0[p]})
        ctrl[f"{p}|dF_ricostruita_vs_form_cal"] = float(np.abs(d_f(Sa, Sb, c0[p] * dP) - X["cols"][f"{p}|form_cal"][rows]).max())
        for tg, (A_, B_) in (("pred", (Sa, Sb)), ("vera", (St_a, St_b))):
            for k, f in enumerate(GRID):
                cols[f"{p}|{tg}|g{k:02d}"] = d_f(A_, B_, f * c0[p] * dP)
                meta[f"{p}|{tg}|g{k:02d}"] = (p, tg, f"g{k:02d}", float(f), float(f * c0[p]))
            cols[f"{p}|{tg}|cor"] = d_f(A_, B_, cor[p] * dP)
            meta[f"{p}|{tg}|cor"] = (p, tg, "cor", cor[p] / c0[p], cor[p])
        cols[f"{p}|shape"] = dP
        meta[f"{p}|shape"] = (p, "-", "d_P", np.nan, np.nan)
        # 1a. shape attenuation (composition_mech estimators)
        sh: dict = {}
        Sh += [{**r, "modello": lab, "colonna": p} for r in cm.shape_shrink({**base, "chi": lab}, dP, sr, W, c0[p], sh)]
        # 2a. size head, per nocrop mesh (as cm.run and ma.run_view)
        Sz += size_stats({**base, "modello": lab, "colonna": p}, M["S"][p], M, cnt, W, ia, ib)
        # audit controls: predicted size only |S_i - S_j|; predicted size + true SR (mirror of true size)
        cols[f"{p}|pred|solo_taglia"] = np.abs(Sa - Sb)
        meta[f"{p}|pred|solo_taglia"] = (p, "pred", "solo_taglia", np.nan, np.nan)
        cols[f"{p}|pred|SR_vera"] = d_f(Sa, Sb, sr)
        meta[f"{p}|pred|SR_vera"] = (p, "pred", "SR_vera", np.nan, np.nan)
    # model-free oracles: true size only; true size and true SR (FR identity up to the translation, ~1)
    cols["oracolo|vera|solo_taglia"] = np.abs(St_a - St_b)
    meta["oracolo|vera|solo_taglia"] = ("oracolo", "vera", "solo_taglia", np.nan, np.nan)
    cols["oracolo|vera|SR_vera"] = d_f(St_a, St_b, sr)
    meta["oracolo|vera|SR_vera"] = ("oracolo", "vera", "SR_vera", np.nan, np.nan)
    for s in SFR.values():
        cols[f"{s}|z"] = X["cols"][f"{s}|z"][rows]
        meta[f"{s}|z"] = (s, "-", "z", np.nan, c_sfr[s])
    # Spearman FR and SR of all columns, same replicas
    names = list(cols)
    V = fm.replicas(cols, {"fr": y, "sr": sr}, a, b, cnt, {("nocrop", "-"): np.arange(len(rows))}, names, workers)[:, 0]
    mi = {c: k for k, c in enumerate(names)}
    Sp = []
    for c in names:
        p, tg, lett, f, cv = meta[c]
        for gi, gt in enumerate(("fr", "sr")):
            lo, hi = ma.ci(V[:, gi, mi[c]])
            Sp.append({**base, "modello": MODELS.get(p, p), "colonna": c, "taglia": tg, "lettura": lett, "fattore": f,
                       "c": cv, "gt": gt, "rho": float(V[0, gi, mi[c]]), "lo": lo, "hi": hi})
    # c of the Spearman FR maximum on the grid (argmax per replica) and point MdAE on the grid
    Cm, Ag, boots = [], [], set()
    one = np.ones(len(y), np.int64)
    ist = {s: k for k, s in enumerate(ma.STATS)}
    for p, lab in MODELS.items():
        for tg in ("pred", "vera"):
            g = [f"{p}|{tg}|g{k:02d}" for k in range(len(GRID))]
            am = np.argmax(V[:, 0, [mi[c] for c in g]], axis=1)
            fmax = GRID[am]
            lo, hi = ma.ci(fmax)
            md = np.asarray([ma.Pair(cols[c], y).stats(one) for c in g])
            for c, r in zip(g, md):
                Ag.append({**base, "modello": lab, "colonna": c, "taglia": tg, "lettura": meta[c][2], "fattore": meta[c][3],
                           "c": meta[c][4], "tipo": "punto", **{s: float(r[ist[s]]) for s in ("mdae", "bias_med", "ccc")}})
            amd = int(np.argmin(md[:, ist["mdae"]]))
            Cm.append({**base, "modello": lab, "colonna": p, "taglia": tg, "c_sintetica": c0[p], "c_oracolo": cor[p],
                       "fattore_max_spearman": float(GRID[am[0]]), "c_max_spearman": float(GRID[am[0]] * c0[p]),
                       "fattore_lo": lo, "fattore_hi": hi, "c_lo": lo * c0[p], "c_hi": hi * c0[p],
                       "spearman_max": float(V[0, 0, mi[g[am[0]]]]), "fattore_min_mdae": float(GRID[amd]),
                       "c_min_mdae": float(GRID[amd] * c0[p]), "mdae_min": float(md[amd, ist["mdae"]]),
                       "griglia_bordo_max": bool(am[0] in (0, len(GRID) - 1))})
            boots |= {f"{p}|{tg}|{G1}", f"{p}|{tg}|cor", g[am[0]]}
    # full agreement (ma.STATS with CI): synthetic c, oracle c, c of the maximum; Single FR (d = c ||z||)
    bcols = {c: cols[c] for c in boots}
    bcols.update({f"{s}|z": c_sfr[s] * cols[f"{s}|z"] for s in SFR.values()})
    _B.update(cols=bcols, y=y, a=a, b=b, cnt=cnt)
    bn = sorted(bcols)
    with mp.get_context("fork").Pool(workers) as pool:
        VB = dict(zip(bn, pool.map(_boot, bn, chunksize=1)))
    A = []
    for c in bn:
        p, tg, lett, f, cv = meta[c]
        A += ma.records(VB[c], {**base, "modello": MODELS.get(p, p), "colonna": c, "taglia": tg, "lettura": lett,
                                "fattore": f, "c": cv})
    # 2c. variants against the synthetic one and gap from Single FR (Compact, same seed), same replicas
    Gp = []
    for p, lab in MODELS.items():
        arr = {"spearman_fr": lambda c: V[:, 0, mi[c]], "mdae": lambda c: VB[c][:, ist["mdae"]]}
        for st, get in arr.items():
            sg = 1.0 if st == "spearman_fr" else -1.0          # positive gap = FORMA worse than Single FR
            x = {v: get(f"{p}|{tg}|{lt}") for v, (tg, lt) in VARIANTS.items()}
            gb = {**base, "modello": lab, "colonna": p, "stat": st}

            def put(nm, rif, d):
                lo_, hi_ = ma.ci(d)
                b_ = d[1:][np.isfinite(d[1:])]
                Gp.append({**gb, "grandezza": nm, "riferimento": rif, "valore": float(d[0]), "lo": lo_, "hi": hi_,
                           "p_le0": float((b_ <= 0).mean())})
            for v in VARIANTS:
                if v != "sintetico":
                    put(f"{v} - sintetico", "sintetico", x[v] - x["sintetico"])
            put("interaction (entrambe - c_oracolo - taglia_vera + sintetico)", "sintetico",
                x["entrambe"] - x["c_oracolo"] - x["taglia_vera"] + x["sintetico"])
            if st == "spearman_fr":                            # audit controls (|dS| does not estimate FR: no MdAE)
                o = get("oracolo|vera|solo_taglia")
                put("taglia_vera - solo taglia vera", "oracolo|vera|solo_taglia", x["taglia_vera"] - o)
                put("solo taglia predetta - solo taglia vera", "oracolo|vera|solo_taglia", get(f"{p}|pred|solo_taglia") - o)
                put("taglia predetta + SR vera - sintetico", "sintetico", get(f"{p}|pred|SR_vera") - x["sintetico"])
                if p in SFR:
                    put("Single FR - solo taglia vera", "oracolo|vera|solo_taglia", get(f"{SFR[p]}|z") - o)
            if p in SFR:
                ref = get(f"{SFR[p]}|z")
                gap = {v: sg * (ref - x[v]) for v in VARIANTS}
                for v in VARIANTS:
                    put(f"distacco Single FR - {v}", SFR[p], gap[v])
                for v in ("c_oracolo", "taglia_vera", "entrambe"):
                    put(f"quota chiusa {v}", SFR[p], (gap["sintetico"] - gap[v]) / gap["sintetico"])
    # 3. Ava: Single FR and d_P with SR
    src = pd.read_csv(ma.SRC["ava"], dtype={"perturbazione": str})
    src = src[(src["passo"] == "confirmatory (+inf)") & (src["insieme_righe"] == "nocrop")]
    sub_ = [c for p in COMPACT for c in (f"{SFR[p]}|z", f"{p}|shape")]
    sr_records(SRr, "ava256", V[:, :, [mi[c] for c in sub_]], sub_, X["seed"], int(len(rows)), None)
    # per-pair Spearman against |true dS|: how much size there is in ||dz|| of Single FR, in |dS_pred| and in d_F
    rk = [*(f"{p}|pred|solo_taglia" for p in MODELS), *(f"{s}|z" for s in SFR.values()), *(f"{p}|pred|{G1}" for p in MODELS)]
    dS = cols["oracolo|vera|solo_taglia"]
    VR = fm.replicas({c: cols[c] for c in rk}, {"fr": dS, "sr": dS}, a, b, cnt, {("nocrop", "-"): np.arange(len(rows))},
                     rk, workers)[:, 0, 0]
    for k, c in enumerate(rk):
        p, tg, lett, f, cv = meta[c]
        lo, hi = ma.ci(VR[:, k])
        Sp.append({**base, "modello": MODELS.get(p, p), "colonna": c, "taglia": tg, "lettura": lett, "fattore": f,
                   "c": cv, "gt": "dS_vera", "rho": float(VR[0, k]), "lo": lo, "hi": hi})
    # direct test of H2: ridge z of Single FR -> true S (development -> Ava)
    Rg, Szr = ridge(ns, X, cnt, W, ia, ib, base, ctrl)
    Sz += Szr
    # ---------------------------------------------------------------- controls
    bad = []
    ctrl["identita_taglia_e_SR_vere_spearman_fr"] = float(V[0, 0, mi["oracolo|vera|SR_vera"]])
    if not ctrl["identita_taglia_e_SR_vere_spearman_fr"] >= 0.99:
        bad.append(f"identity with true size and true SR: {ctrl['identita_taglia_e_SR_vere_spearman_fr']}")
    srcs = {p: ma.SRC["ava"] for p in COMPACT}
    srcs["massive_open"] = ma.SRC["ava_me"]
    sp = {}
    for p, f_ in srcs.items():
        s_ = pd.read_csv(f_, dtype={"perturbazione": str})
        s_ = s_[(s_["passo"] == "confirmatory (+inf)") & (s_["insieme_righe"] == "nocrop")]
        for c, mine, gt in ((f"{p}|form_cal", f"{p}|pred|{G1}", "fr"), (f"{p}|shape", f"{p}|shape", "sr")):
            q = s_[(s_["colonna"] == c) & (s_["gt"] == gt)]
            sp[f"{mine}|{gt}"] = (q, mine, gt)
    q = pd.read_csv(SRC_DG)
    sp[f"{DG}|pred|{G1}|fr"] = (q[(q["colonna"] == f"{DG}|form_cal") & (q["gt"] == "fr") & (q["insieme_righe"] == "nocrop")
                                  & (q["lettura"] == "confirmatory (+inf)")], f"{DG}|pred|{G1}", "fr")
    q = pd.read_csv(SF_DIR / "spearman.csv")
    for s in SFR.values():
        sp[f"{s}|z|fr"] = (q[(q["dominio"] == "ava256") & (q["colonna"] == f"{s}|z") & (q["gt"] == "fr")], f"{s}|z", "fr")
    ctrl["spearman_vs_fonti"] = {}
    for k, (q, mine, gt) in sp.items():
        if len(q) != 1:
            bad.append(f"{k}: {len(q)} rows in the source")
            continue
        x = V[:, 0 if gt == "fr" else 1, mi[mine]]
        lo, hi = ma.ci(x)
        r = q.iloc[0]
        d = max(abs(x[0] - r["rho"]), abs(lo - r["ic_lo"]), abs(hi - r["ic_hi"]))
        ctrl["spearman_vs_fonti"][k] = float(d)
        if not d <= TOL:
            bad.append(f"spearman {k}: {d}")
    T = pd.DataFrame(A)
    P = pd.read_csv(ma.OUT / "agreement.csv")
    P = P[(P["dominio"] == "ava256") & (P["righe"] == "nocrop")]
    Q = pd.read_csv(SF_DIR / "agreement.csv")
    Q = Q[Q["dominio"] == "ava256"]
    ctrl["accordo_vs_fonti"] = {}
    for mine, ref_, col in [(f"{p}|pred|{G1}", P, f"{p}|form_cal") for p in (*COMPACT, "massive_open")] + \
                           [(f"{s}|z", Q, f"{s}|z_cal") for s in SFR.values()]:
        Mg = ref_[ref_["colonna"] == col].merge(T[T["colonna"] == mine], on="stat", suffixes=("", "_qui"),
                                                  validate="one_to_one")
        d = max(rel_dev(Mg, f"{k}_qui", k) for k in ("valore", "lo", "hi")) if len(Mg) == len(ma.STATS) else np.inf
        ctrl["accordo_vs_fonti"][mine] = float(d)
        if not d <= TOL_REL:
            bad.append(f"agreement {mine}: {d} ({len(Mg)} statistics)")
    Z_ = pd.read_csv(ma.OUT / "size.csv")
    Z_ = Z_[(Z_["dominio"] == "ava256") & (Z_["livello"] == "per_mesh")]
    TZ = pd.DataFrame(Sz)
    ctrl["taglia_vs_fonti"] = {}
    for p in (*COMPACT, "massive_open"):
        Mg = Z_[Z_["colonna"] == p].merge(TZ[TZ["colonna"] == p].rename(columns={"grandezza": "stat"}), on="stat",
                                          suffixes=("", "_qui"))
        d = max(rel_dev(Mg, f"{k}_qui", k) for k in ("valore", "lo", "hi")) if len(Mg) == 7 else np.inf
        ctrl["taglia_vs_fonti"][p] = float(d)
        if not d <= TOL_REL:
            bad.append(f"size {p}: {d} ({len(Mg)} statistics)")
    bad += [k for k, v in ctrl.items() if k.endswith("dF_ricostruita_vs_form_cal") and not v <= TOL]
    bad += [k for k, v in ctrl.items() if k.startswith("sviluppo|") and not v["max_abs_vs_full_matrix"] <= TOL]
    ctrl["c_oracolo_taglia_vera"] = "equal to the oracle c: median(d_SR) / median(d_P) does not use S (calib_one rule)"
    ctrl["heldout_json"] = {k: held[k]["tutti"]["uno_su_k"] for k in MODELS}
    ctrl["problemi"] = bad
    write(out("controls.json"), json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[dd] {LAB} controls {json.dumps(ctrl, default=str)}", flush=True)
    if bad:
        raise SystemExit(f"[dd] {LAB} controls failed {bad}: only controls.json written")
    for n, R in (("spearman", Sp), ("agreement", A), ("grid_mdae", Ag), ("cmax", Cm), ("c_oracle", Cor),
                 ("shape", Sh), ("size", Sz), ("gap", Gp), ("sr", SRr), ("ridge", Rg)):
        write_csv(out(f"{n}.csv"), pd.DataFrame(R))


# ---------------------------------------------------------------------------------------------- report

def ci(v, lo, hi, f="%.3f") -> str:
    n = lambda x: (f % x).replace("-", "$-$")       # noqa: E731
    return f"\\ci{{{n(v)}}}{{{n(lo)}}}{{{n(hi)}}}"


def txt(v, lo, hi, d=3) -> str:
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def report() -> None:
    import pandas as pd
    T = {n: pd.read_csv(out(f"{n}.csv")) for n in ("spearman", "agreement", "grid_mdae", "cmax", "c_oracle", "shape",
                                                     "size", "gap", "sr", "ridge")}
    held = json.loads(out("heldout.json").read_text())
    ctrl = json.loads(out("controls.json").read_text())
    rel = lambda n: f"experiments/runs/evidence/posthoc/decomp_diag/{n}.csv"      # noqa: E731

    def row(n, **kw):
        D = T[n]
        for k, v in kw.items():
            D = D[D[k] == v]
        if len(D) != 1:
            raise SystemExit(f"{n} {kw}: {len(D)} rows")
        return D.iloc[0], f"{rel(n)}:{D.index[0] + 2}"

    st = ctrl["stamp"]
    L = [f"# {LAB}: c and size head in the FORMA - Single FR gap on Ava-256", "",
         f"**{LAB}. POST HOC, DESCRIPTIVE, DIAGNOSTIC.** The \"oracle\" readings (oracle c, true size) use Ava-256 "
         "itself and do NOT replace any number of the paper. Generated by `dd.py report` from the CSVs of `dd.py run` (date "
         f"{st['data']}, code commit {st['commit']}); definitions in the docstring of `dd.py`. Ava-256: "
         f"{ctrl['ava_n_righe'] // 1000}.{ctrl['ava_n_righe'] % 1000:03d} nocrop pairs, 200 subjects, 1.000 replicas per "
         f"subject (seed {ctrl['ava_seme']}), 95% percentile CI. Every CSV row has `label` = DIAGNOSI/ORACOLO.", "",
         "Controls (`controls.json`): Spearman against the sources max "
         f"{max(ctrl['spearman_vs_fonti'].values()):.1e}; agreement in mm against mm_agreement and single_fr max relative "
         f"{max(ctrl['accordo_vs_fonti'].values()):.1e}; size head against mm_agreement/size.csv max relative "
         f"{max(ctrl['taglia_vs_fonti'].values()):.1e}; development against full_matrix max "
         f"{max(v['max_abs_vs_full_matrix'] for k, v in ctrl.items() if k.startswith('sviluppo|')):.1e}.", ""]
    # summary table
    L += ["## Summary table (Ava-256, Spearman FR / MdAE mm)", "",
          "| model | synthetic | oracle c | true size | both | Single FR (same seed) |", "|---|---|---|---|---|---|"]
    tex = [f"% {LAB}. Generated by experiments/runs/evidence/posthoc/decomp_diag/dd.py report (POST HOC, DIAGNOSTIC; the oracle "
           "columns use Ava-256 and do not replace numbers of the paper). Ava-256, 398.000 nocrop pairs, 1.000 replicas "
           "per subject (seed 20261011), 95% percentile CI.",
           "% Columns: Model & [synthetic c, predicted size] Spearman FR & MdAE (mm) & [oracle c] Spearman & MdAE & [true "
           "size] Spearman & MdAE & [both] Spearman & MdAE & [Single FR, same seed] Spearman & MdAE \\\\"]
    for p, lab in MODELS.items():
        cells, tcells, refs = [], [], []
        for v, (tg, lt) in VARIANTS.items():
            s, rs = row("spearman", colonna=f"{p}|{tg}|{lt}", gt="fr")
            m, rm = row("agreement", colonna=f"{p}|{tg}|{lt}", stat="mdae")
            cells.append(f"{txt(s.rho, s.lo, s.hi)} / {txt(m.valore, m.lo, m.hi, 2)}")
            tcells += [ci(s.rho, s.lo, s.hi), ci(m.valore, m.lo, m.hi, "%.2f")]
            refs.append(f"{v} {rs}, {rm}")
        if p in SFR:
            s, rs = row("spearman", colonna=f"{SFR[p]}|z", gt="fr")
            m, rm = row("agreement", colonna=f"{SFR[p]}|z", stat="mdae")
            cells.append(f"{txt(s.rho, s.lo, s.hi)} / {txt(m.valore, m.lo, m.hi, 2)}")
            tcells += [ci(s.rho, s.lo, s.hi), ci(m.valore, m.lo, m.hi, "%.2f")]
            refs.append(f"Single FR {rs}, {rm}")
        else:
            cells.append("n/a (no Single FR at this scale)")
            tcells += ["--", "--"]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
        co, rc = row("c_oracle", colonna=p)
        tex += [f"% {lab}: synthetic c {co.c_sintetica:.4f}, oracle c {co.c_oracolo:.4f} ({rc}); " + "; ".join(refs),
                f"{lab} & " + " & ".join(tcells) + f" \\\\ % {LAB}"]
    L += ["", "Sources: " + "; ".join(r for r in tex if r.startswith("% FORMA")).replace("% ", ""), ""]
    # 1a
    L += ["## 1. Transfer of c (H1)", "", "### 1a. Shape attenuation: d_P / d_SR", "",
          "Units: d_P = ||u_i - u_j|| x delta (delta = dp_per_unit of the checkpoint, 0,2441) and d_SR = GT-SR x dP_per_unit "
          f"of the GT json (held-out {held['dP_per_unit_gt']:.4f}, Ava {ctrl['dP_per_unit_sr_ava']:.4f}): both "
          f"\"{ctrl['unita_sr_ava']}\", hence the ratio is dimensionless and 1/c on the held-out sets is the same ratio "
          "of the medians. Held-out: `heldout.json` (Compact: 297.000 pairs of calib_one; Open and DGCNN-Open: 7.474 "
          "pairs of me_calib, ratio of the medians only). Ava: `shape.csv` (estimators of `cm.shape_shrink`).", "",
          "| model | held-out 1/c (all) | held-out 1/c per domain | held-out LS slope | Ava ratio of the medians "
          "| Ava per-pair median | Ava slope through the origin | c x Ava ratio | sources |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, lab in MODELS.items():
        h = held[p]
        doms = ", ".join(f"{d} {h[d]['uno_su_k']:.3f}" for d in ("bfm", "ict", "gnm", "flame2023") if d in h)
        ls = f"{h['tutti']['pendenza_LS_dP_su_dPgt']:.3f}" if "pendenza_LS_dP_su_dPgt" in h["tutti"] else "n/a"
        r1, f1 = row("shape", colonna=p, grandezza="d_P,fit/d_SR rapporto delle mediane")
        r2, f2_ = row("shape", colonna=p, grandezza="d_P,fit/d_SR mediana")
        r3, f3 = row("shape", colonna=p, grandezza="d_P,fit~d_SR pendenza per l'origine")
        L.append(f"| {lab} | {h['tutti']['uno_su_k']:.3f} | {doms} | {ls} | {txt(r1.valore, r1.lo, r1.hi)} | "
                 f"{txt(r2.valore, r2.lo, r2.hi)} | {txt(r3.valore, r3.lo, r3.hi)} | {r1.k_x_valore:.3f} | "
                 f"heldout.json[{p}]; {f1}; {f2_}; {f3} |")
    # 1b
    L += ["", "### 1b. Oracle c (calib_one rule on the Ava rows), predicted size", "",
          "| model | synthetic c | oracle c [CI] | oracle c / synthetic c | Spearman FR | MdAE mm | bias mm | CCC | sources |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, lab in MODELS.items():
        co, rc = row("c_oracle", colonna=p)
        s, rs = row("spearman", colonna=f"{p}|pred|cor", gt="fr")
        q = {k: row("agreement", colonna=f"{p}|pred|cor", stat=k) for k in ("mdae", "bias_med", "ccc")}
        L.append(f"| {lab} | {co.c_sintetica:.4f} | {co.c_oracolo:.4f} [{co.lo:.4f}, {co.hi:.4f}] | "
                 f"{co.rapporto_c_oracolo_su_sintetica:.3f} | {txt(s.rho, s.lo, s.hi)} | "
                 f"{txt(q['mdae'][0].valore, q['mdae'][0].lo, q['mdae'][0].hi, 2)} | "
                 f"{txt(q['bias_med'][0].valore, q['bias_med'][0].lo, q['bias_med'][0].hi, 2)} | "
                 f"{txt(q['ccc'][0].valore, q['ccc'][0].lo, q['ccc'][0].hi)} | {rc}; {rs}; "
                 + ", ".join(v[1] for v in q.values()) + " |")
    L += ["", "CI of the oracle c: per-replica weighted medians (the point `c_oracolo` uses np.median as calib_one; "
          "`c_oracolo_wmed` in c_oracle.csv is the lower weighted median). CIs of the statistics conditional on the point "
          "c.", ""]
    # 1c
    L += ["### 1c. Sensitivity curve (c = c_synth x 2^t, 21 points from 0,5x to 2x)", "",
          "Maximum of Spearman FR on the grid, CI of the factor = percentiles of the per-replica argmax (`cmax.csv`); "
          "MdAE: point at each c (`grid_mdae.csv`), CI at the synthetic, oracle and maximum c (`agreement.csv`).", "",
          "| model | size | synthetic c | oracle c | c of the Spearman maximum [CI] (factor) | Spearman at the maximum [CI] | "
          "MdAE at the maximum [CI] | c of the MdAE minimum (factor) | minimum MdAE | sources |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p, lab in MODELS.items():
        for tg in ("pred", "vera"):
            r, rr = row("cmax", colonna=p, taglia=tg)
            k = int(np.argmin(np.abs(GRID - r.fattore_max_spearman)))
            s, rs = row("spearman", colonna=f"{p}|{tg}|g{k:02d}", gt="fr")
            m, rm = row("agreement", colonna=f"{p}|{tg}|g{k:02d}", stat="mdae")
            L.append(f"| {lab} | {tg} | {r.c_sintetica:.4f} | {r.c_oracolo:.4f} | {r.c_max_spearman:.4f} "
                     f"[{r.c_lo:.4f}, {r.c_hi:.4f}] ({r.fattore_max_spearman:.3f}x{', BOUNDARY' if r.griglia_bordo_max else ''}) | "
                     f"{txt(s.rho, s.lo, s.hi)} | {txt(m.valore, m.lo, m.hi, 2)} | {r.c_min_mdae:.4f} "
                     f"({r.fattore_min_mdae:.3f}x) | {r.mdae_min:.2f} | {rr}; {rs}; {rm} |")
    L += ["", "Full curve (predicted size): factor, c, Spearman FR [CI], point MdAE.", ""]
    for p, lab in MODELS.items():
        L += [f"**{lab}**", "", "| factor | c | Spearman FR (pred) | MdAE (pred) | Spearman FR (true) | MdAE (true) |",
              "|---|---|---|---|---|---|"]
        for k in range(len(GRID)):
            cc_ = {tg: (row("spearman", colonna=f"{p}|{tg}|g{k:02d}", gt="fr")[0],
                        row("grid_mdae", colonna=f"{p}|{tg}|g{k:02d}")[0]) for tg in ("pred", "vera")}
            L.append(f"| {GRID[k]:.3f} | {GRID[k] * row('c_oracle', colonna=p)[0].c_sintetica:.4f} | " + " | ".join(
                f"{txt(s.rho, s.lo, s.hi)} | {m.mdae:.2f}" for s, m in cc_.values()) + " |")
        L.append("")
    L += [f"Rows: `{rel('spearman')}` (columns `<model>|pred|gNN`, `|vera|gNN`), `{rel('grid_mdae')}`.", ""]
    # 2a
    L += ["## 2. Predicted size (H2)", "", "### 2a. Size head on Ava (per nocrop mesh, 1.000 meshes)", "",
          "| model | median S_pred/S_true | OLS slope S_pred~S_true | RMS ratio dS_pred/dS | MAE mm | MdAE mm | "
          "bias mm | sources |", "|---|---|---|---|---|---|---|---|"]
    for p, lab in MODELS.items():
        g = ["S_pred/S_vero mediana", "S_pred~S_vero pendenza OLS", "rapporto RMS dS_pred/dS (coppie)", "mae", "mdae",
             "bias_med"]
        rr = [row("size", colonna=p, grandezza=x) for x in g]
        L.append(f"| {lab} | " + " | ".join(txt(r.valore, r.lo, r.hi, 3 if i < 3 else 2) for i, (r, _) in enumerate(rr))
                 + f" | {rr[0][1]}..{rr[-1][1].split(':')[-1]} |")
    # 2a-bis: the same head per domain (development from mm_agreement/size.csv, Ava from here)
    src = REPO / "experiments/runs/evidence/posthoc/mm_agreement/size.csv"
    Zs = pd.read_csv(src)
    L += ["", "### 2a-bis. Size head per domain: development against Ava (per nocrop mesh)", "",
          f"Development and FaMoS: `{src.relative_to(REPO)}` (per_mesh level); Ava: `{rel('size')}`. MAE mm and Pearson [CI].", "",
          "| domain | " + " | ".join(MODELS.values()) + " |", "|---|" + "---|" * len(MODELS)]
    for v in (*DEV, "ava256"):
        cells = []
        for p in MODELS:
            if v == "ava256":
                q = {k: row("size", colonna=p, grandezza=k) for k in ("mae", "pearson")}
            else:
                D = Zs[(Zs["dominio"] == v) & (Zs["colonna"] == p) & (Zs["livello"] == "per_mesh")]
                q = {k: (D[D["stat"] == k].iloc[0], f"{src.relative_to(REPO)}:{D[D['stat'] == k].index[0] + 2}")
                     for k in ("mae", "pearson") if (D["stat"] == k).sum() == 1}
            cells.append(f"{txt(q['mae'][0].valore, q['mae'][0].lo, q['mae'][0].hi, 2)}; r "
                         f"{txt(q['pearson'][0].valore, q['pearson'][0].lo, q['pearson'][0].hi)} "
                         f"({q['mae'][1].split('/')[-1]},{q['pearson'][1].split(':')[-1]})" if q else "n/a")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L += ["", "### 2b. d_F with the true size", "",
          "The oracle c recomputed with the true size is identical to the oracle c: the rule (median d_SR / median d_P) "
          "does not use S. For a size-dependent \"oracle\" c see the Spearman maximum with true size (1c).", "",
          "| model | synthetic c: Spearman FR | MdAE | oracle c: Spearman FR | MdAE | sources |", "|---|---|---|---|---|---|"]
    for p, lab in MODELS.items():
        cells, refs = [], []
        for lt in (G1, "cor"):
            s, rs = row("spearman", colonna=f"{p}|vera|{lt}", gt="fr")
            m, rm = row("agreement", colonna=f"{p}|vera|{lt}", stat="mdae")
            cells += [txt(s.rho, s.lo, s.hi), txt(m.valore, m.lo, m.hi, 2)]
            refs += [rs, rm]
        L.append(f"| {lab} | " + " | ".join(cells) + f" | {'; '.join(refs)} |")
    # 2c
    L += ["", "### 2c. Decomposition of the gap (paired differences on the same replicas)", "",
          "Gap = Single FR - FORMA for Spearman, FORMA - Single FR for MdAE (positive = FORMA worse). Closed share = "
          "(synthetic gap - variant gap) / synthetic gap. Interaction = both - oracle c - true "
          "size + synthetic (on the statistic). `p_le0` = fraction of replicas <= 0.", "",
          "| model | statistic | quantity | value [CI] | p_le0 | source |", "|---|---|---|---|---|---|"]
    for i, r in T["gap"].iterrows():
        L.append(f"| {r.modello} | {r.stat} | {r.grandezza} | {txt(r.valore, r.lo, r.hi)} | {r.p_le0:.3f} | "
                 f"{rel('gap')}:{i + 2} |")
    # 2d: size-only oracles, mirror (predicted size + true SR), Spearman against |true dS|
    L += ["", "### 2d. Decomposition controls (Spearman FR, same rows and replicas)", "",
          "Model-free oracles: |S_i - S_j| with the true size; d_F with true size and true SR (FR identity up to the "
          "translation, expected ~1). Per model: |S_i - S_j| with the predicted size; d_F with the predicted size and the true "
          "SR (mirror control of the \"true size\"). Last column: per-pair Spearman against |true dS| (how much "
          "size there is in the distance).", "",
          "| column | Spearman FR [CI] | Spearman SR [CI] | Spearman with abs(true dS) [CI] | sources |", "|---|---|---|---|---|"]
    for c in ["oracolo|vera|solo_taglia", "oracolo|vera|SR_vera",
              *(f"{p}|{x}" for p in MODELS for x in ("pred|solo_taglia", "pred|SR_vera", f"vera|{G1}", f"pred|{G1}")),
              *(f"{s}|z" for s in SFR.values())]:
        cells, refs = [], []
        for gt in ("fr", "sr", "dS_vera"):
            D = T["spearman"]
            D = D[(D["colonna"] == c) & (D["gt"] == gt)]
            if len(D) == 1:
                cells.append(txt(D.iloc[0].rho, D.iloc[0].lo, D.iloc[0].hi))
                refs.append(str(D.index[0] + 2))
            else:
                cells.append("--")
        L.append(f"| {c} | " + " | ".join(cells) + f" | {rel('spearman')}:{','.join(refs)} |")
    L += ["", f"Paired differences (true size minus true size only, predicted size only minus true size only, predicted "
          f"size + true SR minus synthetic, Single FR minus true size only): rows of `{rel('gap')}` above.", ""]
    # 2e: ridge z of Single FR -> true S
    Rg = T["ridge"]
    L += ["### 2e. Direct test of H2: ridge from the Single FR z to the true size (development -> Ava)", "",
          "Trained on the nocrop meshes of HIFI3D, FaceScape and FaceVerse (embeddings of full_matrix, S = FR centroid "
          "size); lambda chosen A POSTERIORI by leave-one-domain-out Pearson (mean over the 3 held-out domains); evaluated on the "
          "1.000 nocrop meshes of Ava with per-subject CI (statistics of 2a). Comparison: the size head (2a).", "",
          "| column | lambda | chosen | LODO Pearson hifi3d / facescape / faceverse (mean) | Ava Pearson [CI] | Ava MAE mm [CI] "
          "| Ava OLS slope [CI] | Ava bias mm [CI] |", "|---|---|---|---|---|---|---|---|"]
    for (s, lam), D in Rg.groupby(["colonna", "lambda"], sort=False):
        g = {r.grandezza: r for r in D.itertuples()}
        L.append(f"| {s} | {lam:g} | {'YES' + (' (boundary)' if D['griglia_bordo'].any() else '') if D['scelto'].any() else ''} | "
                 + " / ".join(f"{g[f'LODO pearson {v}'].valore:.3f}" for v in ("hifi3d", "facescape", "faceverse"))
                 + f" ({g['LODO pearson media'].valore:.3f}) | "
                 + " | ".join(txt(g[k].valore, g[k].lo, g[k].hi, d) for k, d in (
                     ("pearson", 3), ("mae", 2), ("S_pred~S_vero pendenza OLS", 3), ("bias_med", 2))) + " |")
    L += ["", f"Rows: `{rel('ridge')}`; size head: `{rel('size')}` (Pearson and MAE per model).", ""]
    # 3
    L += ["", "## 3. A single reading: Spearman with SR", "",
          "Single FR (d = ||z_i - z_j||) against d_P of FORMA-Compact of the same seed, nocrop rows; development: rows and "
          "replicas of full_matrix (values identical to full_matrix/spearman.csv, check); delta = Single FR - d_P.", "",
          "| domain | Single FR s1 SR | d_P s1 SR | delta s1 | Single FR s2 SR | d_P s2 SR | delta s2 | sources |",
          "|---|---|---|---|---|---|---|---|"]
    for v in (*DEV, "ava256"):
        cells, refs = [], []
        for p in COMPACT:
            for c in (f"{SFR[p]}|z", f"{p}|shape", f"{SFR[p]}|z - {p}|shape"):
                r, rr = row("sr", dominio=v, colonna=c, gt="sr")
                cells.append(txt(r.rho, r.lo, r.hi))
                refs.append(rr.split(":")[-1])
        L.append(f"| {v} | " + " | ".join(cells) + f" | {rel('sr')}:{','.join(refs)} |")
    L.append("")
    md = THIS / "results.md"
    old = md.read_text() if md.exists() else ""
    tail = old[old.index("\n## 4."):] if "\n## 4." in old else ""
    write(md, "\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))
    write(THIS / "rows.tex", "\n".join(tex) + "\n")
    print("\n".join(tex))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("heldout", "run", "report"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    {"heldout": heldout, "run": lambda: run(a.workers), "report": report}[a.stage]()


if __name__ == "__main__":
    main()

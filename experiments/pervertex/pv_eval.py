#!/usr/bin/env python3
"""Per-vertex maps from the FORMA codes (POST HOC, EXPLORATORY): evaluation of the selected decoders.

    v3_work/unified_gt/run.sh experiments/pervertex/pv_eval.py --workers 32       (pv.sbatch, eval step; READS THE GT, Ava-256 too)
    v3_work/unified_gt/run.sh experiments/pervertex/pv_eval.py --report          (only results.md and figures from the files already written)

Plan: ``design notes (not included)`` sec. 3-4. Decoders from ``pv_train.py`` (already selected on the synthetic
held-out sets), embeddings already computed and read (no encoder here). Truth = FR configuration of the neutral shape
(robust rigid towards mu, mm; the construction of ``train_fr_sr._factor_chunk`` in float64), used ONLY as truth;
checked against the saved FR matrices. Ava-256 descriptive only and read-only: truth from ``ava_gt.load``
(no writes), embeddings and fits of the frozen run; no writes under ``experiments/runs/evidence/ava256_conf``.

Domains (``DOMAINS``): HIFI3D, FaceScape (dev), neutral FaceVerse, FaMoS TEST (the 15 gallery scans) = the 4 clean ones
of the criteria; FaceVerse with expressions (failure case); Ava-256 (descriptive). Meshes: evaluated subjects of the
matrix x 5 variants without crop (crop separately); FaMoS one scan per subject.

Methods: ``linear``, ``mlp`` (decoders, per encoder), ``size_only`` (exp(s) z̄), ``fit_gnm`` and ``fit_flame2023`` (vB beta
of ``fit_e1.npz``: identity mesh mu + B beta of the fit model on the FR region with the E8 map of
``sources.MMSource`` and the targets of ``targets.CanonTargets``, i.e. the construction of the truth), ``icp`` (pairs
only: rigid ICP of the second mesh onto the first and point-to-surface distance from the region points of the first,
placed with the TRUE correspondence: reference only).

Per mesh: ``rms`` = sqrt(Σ W ||â - a^c||²), ``vmed`` = per-vertex median of ||â - a^c||, ``shape`` = S_ref sqrt(Σ W
||ẑ - z||²) (shape-only error at the reference size); diagnostic ``bias_share_{rms,shape}`` = share
of the squared error due to the mean residual of the domain (not in the plan: added after the trial on FaceScape and FaMoS,
before the full run). Per pair (``N_PAIRS`` pairs of different identities in
different variants, ``rng(SEED)``; FaMoS all 105): m̂_k = ||â_ak - â_bk||, m_k = ||a^c_ak - a^c_bk||; ``mdae`` =
median_k |m̂ - m|, ``r`` = Pearson across the vertices; ``disc`` = median_k |m̂(a, b) - m̂(a, b')| with b' = the same
identity in another variant without crop. Then the medians (95% percentile CI, ``N_BOOT`` per-subject replicates, seed
``BOOT_SEED``; pairs weighted c_a c_b). Distances: ``rms_pair`` = sqrt(Σ W ||â_a - â_b||²) against FR (with the centroid
term) and centred FR, and d_F (calibrated c of the model) against FR: Spearman and MdAE in mm.
Criteria (sec. 4, linear decoder, per encoder): C1 r_linear >= 0.5 and r_linear - r_size_only >= 0.10; C2 shape_linear <=
0.8 shape_size_only; "works" if C1 and C2 hold on at least 3 of the 4 clean domains.

Outputs in ``experiments/runs/evidence/posthoc/pervertex/``: ``mesh.csv``, ``pairs.csv``, ``synthetic.csv``, ``criteria.json``,
``controls.json``, ``results.md`` (the text from "## Lettura" (Reading) onwards is preserved), ``heatmaps.png``,
``pair_<domain>.png``; ``fig_data.npz`` outside git (``experiments/runs/pervertex``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (THIS, REPO, REPO / "v3_work/canonical_gt", REPO / "experiments/baselines_mm", REPO / "experiments/baselines_param",
           REPO / "experiments/ava256", REPO / "experiments/famos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pv_train as pt  # noqa: E402  (decoders, synthetic truth, weights)

OUT, RUNS = pt.OUT, pt.RUNS
SEED, N_PAIRS, N_BOOT, BOOT_SEED = 20261027, 2000, 1000, 1234
NOCROP = ("down8k", "noisy", "original", "remesh", "up60k")
CLEAN = ("hifi3d", "facescape", "faceverse_neutral", "famos")
DOMAINS = CLEAN + ("faceverse", "ava256")
NAME = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse_neutral": "FV neutral", "famos": "FaMoS",
        "faceverse": "FaceVerse expr.", "ava256": "Ava-256 (descr.)"}
FITS = ("gnm", "flame2023")
DECS = ("linear", "mlp", "size_only")
EV = REPO / "experiments/runs/evidence"
C3F_EVAL = EV / "trainer_v3/ablations/c3f_eval"
EMB_ROOT = {"hifi3d": C3F_EVAL / "form_hifi", "facescape": C3F_EVAL / "form_devfs", "faceverse": C3F_EVAL / "form_fv_expr",
            "faceverse_neutral": EV / "faceverse_neutral/embed"}
EMB_TAG = {"compact": ("scale_v3factorizedfulle072", "v3factorizede072"),
           "open": ("scale_v3factorizedmassopenfulle230", "v3factorizedmassopene230")}
FAMOS_LAT = REPO / "datasets/FAMOS/eval/embeddings"
AVA_SPEC = {"compact": (REPO / "experiments/ava256/spec/ava256.json", "models", "factorized_s1234"),
            "open": (EV / "massive_eval/ava256/spec.json", "desc_models", "massive_open")}
AVA_FITS = REPO / "experiments/runs/ava256_conf/baselines_param/ava256"
CALIB_CSV = EV / "trainer_v3/factorized_calibration.csv"
OPEN_CALIB = EV / "massive_eval/calib/open.json"
OPEN_ZS_C3F = EV / "massive_eval/calib_paper/open/embeddings.npz"   # Open, zs pipeline, C3F held-out ICT and GNM
EVAL_GT = REPO / "datasets/CANONICAL_GT/eval"
AVA_GT = REPO / "datasets/AVA256/gt"


# ------------------------------------------------------------------------------------------- statistics

def wmed_rep(v: np.ndarray, Wr: np.ndarray) -> np.ndarray:
    """Weighted (lower) medians of v with the weights of each replicate (R, n): (R,)."""
    ok = np.isfinite(v)
    v, Wr = v[ok], Wr[:, ok]
    o = np.argsort(v, kind="stable")
    cw = np.cumsum(Wr[:, o], axis=1)
    k = (cw < 0.5 * cw[:, -1:]).sum(1)
    return v[o][np.minimum(k, len(v) - 1)]


def med_ci(v: np.ndarray, Wr: np.ndarray) -> tuple[float, float, float]:
    r = wmed_rep(v, Wr)
    return float(r[0]), float(np.percentile(r[1:], 2.5)), float(np.percentile(r[1:], 97.5))


def counts(n: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return np.stack([np.ones(n, np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).correlation)


def rowwise_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Ac * Bc).sum(1) / np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1))


# ------------------------------------------------------------------------------------------------- truth

def factor64(cn, d: str, P: np.ndarray) -> dict:
    """a (robust rigid towards mu, mm), c, S: ``train_fr_sr._factor_chunk`` in float64."""
    X = cn.to_F(d, P)
    a = cn.rigid_robust(X)["a"]
    return {"a": a, "c": cn.centroid(a), "S": cn.centroid_size(a)}


def fr_matrix(a: np.ndarray) -> np.ndarray:
    W = pt.weights()
    S = (np.sqrt(W)[None, :, None] * a).reshape(len(a), -1)
    G = (S ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None, :] - 2.0 * S @ S.T
    D = np.sqrt(np.clip(G, 0.0, None))
    np.fill_diagonal(D, 0.0)                          # as in train_fr_sr.save_eval
    return 0.5 * (D + D.T)


def saved_fr(path: Path, ids: list[str]) -> np.ndarray:
    js = json.loads(path.with_suffix(".json").read_text())
    if js["units"] != "mm":
        raise SystemExit(f"{path}: units {js['units']}")
    with np.load(path, allow_pickle=True) as z:
        pos = {str(s): i for i, s in enumerate(z["names"])}
        ii = [pos[s] for s in ids]
        return np.asarray(z["D_orig"], np.float64)[np.ix_(ii, ii)] * float(js["mm_per_unit"])


def truth(dom: str, cn, ctrl: dict) -> dict:
    """{subject: {a, c, S, P_mm}} of the neutral shape; P_mm = region points in the mm frame of the meshes."""
    import blmm
    import cgt
    if dom in ("hifi3d", "facescape", "faceverse", "faceverse_neutral"):
        gt = blmm.VIEWS[dom]["gt"]
        nat = cgt.native_points(gt, cn)
        keep = blmm.subjects(dom)
        pos = {s: i for i, s in enumerate(nat["ids"])}
        ii = np.asarray([pos[s] for s in keep])
        T = factor64(cn, nat["domain"], nat["P"][ii])
        P_mm = blmm.to_mm(dom, nat["P"][ii].reshape(-1, 3)).reshape(len(ii), -1, 3)
        ref = saved_fr(EVAL_GT / f"{gt}_fr.npz", keep)
        ids = keep
    elif dom == "famos":
        import famos_common as fc
        nat = cgt.native_points("famos", cn)
        te = np.flatnonzero(nat["split"] == "test")
        ids = [fc.view_id(nat["ids"][i]) for i in te]
        T = factor64(cn, "famos", nat["P"][te])
        P_mm = nat["P"][te]                                       # FLAME registrations in mm
        ref = saved_fr(EVAL_GT / "famos_test_fr.npz", ids)
    else:
        import ava_common as ac
        import ava_gt
        data = ava_gt.load()
        caps, iv = data["caps"], np.flatnonzero(data["valid"])
        cn.frames[ava_gt.NAME] = {"u": ava_gt.U_MM, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
        pos = {caps[i]["ava_id"]: k for k, i in enumerate(iv)}
        ie = np.asarray([pos[x] for x in ac.split()["evaluation"] if x in pos])
        ids = [caps[iv[k]]["view_id"] for k in ie]
        P = data["P"][iv][ie]
        T = factor64(cn, ava_gt.NAME, P)
        f = ava_spec("compact")["frame"]
        P_mm = float(f["u"]) * P @ np.asarray(f["R"]).T + np.asarray(f["t"])
        ref = saved_fr(AVA_GT / "ava256_eval_fr.npz", ids)
    ctrl[f"{dom}_fr_vs_saved_max_abs_mm"] = float(np.abs(fr_matrix(T["a"]) - ref).max())
    return {s: {"a": T["a"][k], "c": T["c"][k], "S": float(T["S"][k]), "P_mm": P_mm[k]} for k, s in enumerate(ids)}


# ---------------------------------------------------------------------------------------------- embedding

_SPEC: dict = {}


def ava_spec(model: str) -> dict:
    if model not in _SPEC:
        _SPEC[model] = json.loads(AVA_SPEC[model][0].read_text())
    return _SPEC[model]


def embeddings(model: str, dom: str) -> tuple[dict, str]:
    """({(subject, topology): [s, u]}, checkpoint) read from the files already computed."""
    import blmm
    if dom == "famos":
        tag = EMB_TAG[model][1]
        with np.load(FAMOS_LAT / f"latent_{tag}full_test_view.npz") as z:
            rows = [r for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
            Z = {(r["view_id"], "scan_gallery"): np.asarray(z[r["name"]], np.float64) for r in rows}
        ck = json.loads((C3F_EVAL / "famos" / tag / "results.json").read_text())["checkpoint"]
        return Z, str(ck)
    if dom == "ava256":
        s = ava_spec(model)
        m = s["columns"][AVA_SPEC[model][1]][AVA_SPEC[model][2]]
        p, ck = REPO / m["embeddings"], m["checkpoint"]
    else:
        hits = sorted(EMB_ROOT[dom].glob(f"data_*/{EMB_TAG[model][0]}*/zs_zeroshot/embeddings.npz"))
        if len(hits) != 1:
            raise SystemExit(f"{model} {dom}: {len(hits)} embedding files")
        p, ck = hits[0], None
    with np.load(p, allow_pickle=True) as z:
        Z = {(str(a), str(b)): np.asarray(r, np.float64) for a, b, r in zip(z["subjects"], z["topologies"], z["Z"])}
        ck = ck or str(z["checkpoint"])
    return Z, str(ck)


def checkpoints() -> dict:
    import me_calib
    with np.load(pt.pd_.CALIB_EMB, allow_pickle=True) as z:
        c = str(z["checkpoint"])
    return {"compact": Path(c).resolve(), "open": me_calib.checkpoint("open").resolve()}


def form_params(model: str, ck: Path) -> tuple[float, float]:
    """(c, d_P per unit of ||u||) fixed beforehand: Compact from factorized_calibration.csv, Open from massive_eval/calib."""
    if model == "compact":
        r = pd.read_csv(CALIB_CSV).set_index("key").loc["factorized_s1234"]
        return float(r["c_median"]), float(r["dp_per_unit"])
    d = json.loads(OPEN_CALIB.read_text())
    if (REPO / d["checkpoint"]).resolve() != ck:
        raise SystemExit(f"{OPEN_CALIB}: different checkpoint")
    return float(d["c_median"]), float(d["dp_per_unit"])


# ------------------------------------------------------------------------------------------------ fit

_FIT: dict = {}


def fit_configs(dom: str, keys: list, ctrl: dict) -> dict:
    """{fit: (a^c (n, 1478, 3), S (n,))} on the keys; NaN where the vB fit failed or is missing."""
    import sources as S
    from targets import CanonTargets
    if not _FIT:
        uni = S.Unified()
        _FIT.update({m: S.MMSource(m, uni, purpose="release") for m in FITS})
        _FIT["tg"] = CanonTargets()
    out = {}
    for m in FITS:
        root = AVA_FITS if dom == "ava256" else EV / "baselines_param" / dom
        with np.load(root / m / "fit_e1.npz", allow_pickle=True) as z:
            fk = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
            beta = {k: np.asarray(b, np.float64) for k, b in zip(fk, z["vb_beta"])}
            D_bp = np.asarray(z["D_vb_fr"], np.float64)
        Ac = np.full((len(keys), len(pt.weights()), 3), np.nan)
        Sz = np.full(len(keys), np.nan)
        ok = [k for k, key in enumerate(keys) if key in beta and np.isfinite(beta[key]).all()]
        if ok:
            P = np.stack([_FIT[m].neutral_points(beta[keys[k]]) for k in ok])
            t = _FIT["tg"](m, P)
            a = np.asarray(t["fr"], np.float64).reshape(len(ok), -1, 3) / _FIT["tg"].sq[None]
            Ac[ok] = a - np.asarray(t["c"])[:, None]
            Sz[ok] = t["S"]
            # check: FR on the FR region against the fit's FR on the model region (bp.mesh_distances)
            fp = {k: i for i, k in enumerate(fk)}
            jj = np.asarray([fp[keys[k]] for k in ok])
            iu = np.triu_indices(len(ok), 1)
            ctrl[f"{dom}_fit_{m}_spearman_FR_E8_vs_bp_region"] = spearman(fr_matrix(a)[iu], D_bp[np.ix_(jj, jj)][iu])
        ctrl[f"{dom}_fit_{m}_finite"] = f"{len(ok)}/{len(keys)}"
        out[m] = (Ac, Sz)
    return out


# ------------------------------------------------------------------------------------------------ ICP

_ICP: dict = {}


def _mesh_mm(dom: str, key: tuple) -> tuple[np.ndarray, np.ndarray]:
    import blmm
    s, t = key
    if dom == "famos":
        row = next(r for r in blmm.famos_manifest() if r["view_id"] == s and r["kind"] == "scan" and r["role"] == "gallery")
        V, F = blmm.load_raw(blmm.VIEWS["famos"]["dir"] / f"{row['name']}.npz")
        return blmm.to_mm("famos", V, row["name"]), F
    if dom == "ava256":
        sp = ava_spec("compact")
        V, F = blmm.load_raw(REPO / sp["dir"] / f"{s}_GTready_{t}.npz")
        f = sp["frame"]
        return float(f["u"]) * V @ np.asarray(f["R"]).T + np.asarray(f["t"]), F
    V, F = blmm.load_raw(blmm.mesh_path(dom, s, t))
    return blmm.to_mm(dom, V), F


def _icp_task(task) -> tuple[np.ndarray, float]:
    """(distances (1478,), median distance of the first identity's points from its mesh)."""
    import bp
    from ugt import Surface
    dom, ka, kb, P = task
    Va, Fa = _mesh_mm(dom, ka)
    Vb, Fb = _mesh_mm(dom, kb)
    d0 = float(np.median(Surface(Va, Fa).closest(P)["dist"]))
    if d0 > 1.0:                                       # points not in the mesh frame: rigid fit of the points onto the mesh
        T = bp.rigid_icp(P, Va, 1000.0, np.eye(4))
        T = bp.rigid_icp(P, Va, 10.0, T)
        P = P @ T[:3, :3].T + T[:3, 3]
    T = np.eye(4)
    T[:3, 3] = Va.mean(0) - Vb.mean(0)
    T = bp.rigid_icp(Vb, Va, 1000.0, T)
    T = bp.rigid_icp(Vb, Va, 10.0, T)
    return Surface(Vb @ T[:3, :3].T + T[:3, 3], Fb).closest(P)["dist"], d0


# --------------------------------------------------------------------------------------------- evaluation

def sample_pairs(subj: np.ndarray, topo: np.ndarray, n: int, rng) -> np.ndarray:
    """(n, 3): (a, b, b') mesh indices, different subjects and variants; b' = subject of b in another variant (-1 if
    none). All pairs if there are fewer than n (FaMoS)."""
    by = {(s, t): i for i, (s, t) in enumerate(zip(subj, topo))}
    cand = [(i, j) for i in range(len(subj)) for j in range(i + 1, len(subj)) if subj[i] != subj[j] and
            (topo[i] != topo[j] or len(set(topo)) == 1)]
    pick = cand if len(cand) <= n else [cand[k] for k in np.sort(rng.choice(len(cand), n, replace=False))]
    out = []
    for i, j in pick:
        alt = [by[(subj[j], t)] for t in sorted(set(topo)) if t != topo[j] and (subj[j], t) in by]
        out.append((i, j, alt[int(rng.integers(len(alt)))] if alt else -1))
    return np.asarray(out, np.int64)


def mesh_metrics(Ahat: np.ndarray, Zhat: np.ndarray, Ac: np.ndarray, S: np.ndarray) -> dict:
    e = np.linalg.norm(Ahat - Ac, axis=-1)
    W = pt.weights()
    z = Ac / S[:, None, None]
    return {"rms": np.sqrt(np.einsum("v,nv->n", W, e ** 2)), "vmed": np.median(e, 1), "e": e,
            "shape": S * np.sqrt(np.einsum("v,nv->n", W, ((Zhat - z) ** 2).sum(-1)))}


def pair_maps(A: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A[P[:, 0]] - A[P[:, 1]], axis=-1)


def evaluate_domain(dom: str, models: list, decs: dict, ck: dict, cn, workers: int, ctrl: dict, fig: dict,
                    extra=None, icp: bool = True) -> tuple:
    """``extra(dom, keys, T, P, emb)`` -> {model: {method: (â, ẑ)}}: added methods (``pv_snap.py``); ``icp``: the
    ICP baseline (expensive)."""
    import multiprocessing as mp
    t0 = time.time()
    T = truth(dom, cn, ctrl)
    emb = {m: embeddings(m, dom) for m in models}
    for m in models:
        if Path(emb[m][1]).resolve() != ck[m]:
            raise SystemExit(f"{dom} {m}: embeddings with checkpoint {emb[m][1]}, expected {ck[m]}")
    keys = sorted(set.intersection(*[set(emb[m][0]) for m in models]))
    keys = [k for k in keys if k[0] in T]
    ns = len({k[0] for k in keys})
    if ns != len(T):
        raise SystemExit(f"{dom}: embeddings for {ns} subjects out of {len(T)}")
    subjects = sorted(T)
    s2i = {s: i for i, s in enumerate(subjects)}
    subj = np.asarray([s2i[k[0]] for k in keys])
    topo = np.asarray([k[1] for k in keys])
    Ac = np.stack([T[k[0]]["a"] - T[k[0]]["c"] for k in keys])
    Afull = np.stack([T[k[0]]["a"] for k in keys])
    S = np.asarray([T[k[0]]["S"] for k in keys])
    nc = topo != "crop"
    C = counts(len(subjects))
    rng = np.random.default_rng(SEED)
    ix = np.flatnonzero(nc)
    Q = sample_pairs(subj[ix], topo[ix], N_PAIRS, rng)
    P = ix[Q]
    P[Q[:, 2] < 0, 2] = -1
    X = extra(dom, keys, T, P, emb) if extra else {}
    W = pt.weights()
    m_true = pair_maps(Ac, P)
    mesh_rows, pair_rows = [], []
    Wm = C[:, subj]
    Wp = C[:, subj[P[:, 0]]] * C[:, subj[P[:, 1]]]

    def add_mesh(model, method, Ahat, Zhat, sel):
        M = mesh_metrics(Ahat[sel], Zhat[sel], Ac[sel], S[sel])
        r = {"dominio": dom, "modello": model, "metodo": method, "insieme": "crop" if not nc[sel].any() else "nocrop",
             "n_mesh": int(np.isfinite(M["rms"]).sum())}
        for k in ("rms", "vmed", "shape"):
            r[k], r[f"{k}_lo"], r[f"{k}_hi"] = med_ci(M[k], Wm[:, sel])
        # diagnostic: share of the squared error common to the whole domain (mean residual across the meshes)
        for k, R in (("rms", Ahat[sel] - Ac[sel]), ("shape", S[sel][:, None, None] * (Zhat[sel] - Ac[sel] / S[sel][:, None, None]))):
            R = R[np.isfinite(R).all((1, 2))]
            r[f"bias_share_{k}"] = float(np.einsum("v,v->", W, (R.mean(0) ** 2).sum(-1)) /
                                         np.einsum("v,nv->n", W, (R ** 2).sum(-1)).mean())
        mesh_rows.append(r)
        if r["insieme"] == "nocrop":                     # map: mean over variants, median across identities
            e = M["e"]
            per_id = np.stack([np.nanmean(e[subj[sel] == i], 0) for i in np.unique(subj[sel])])
            fig[f"heat|{dom}|{model}|{method}"] = np.nanmedian(per_id, 0)

    def add_pairs(model, method, mh, extra=None):
        ok = np.isfinite(mh).all(1)
        mdae = np.where(ok, np.median(np.abs(mh - m_true), 1), np.nan)
        r_ = np.where(ok, rowwise_pearson(mh, m_true), np.nan)
        r = {"dominio": dom, "modello": model, "metodo": method, "n_coppie": int(ok.sum())}
        for k, v in (("mdae", mdae), ("r", r_)):
            r[k], r[f"{k}_lo"], r[f"{k}_hi"] = med_ci(v, Wp)
        r.update(extra or {})
        pair_rows.append(r)
        fig[f"pair_r|{dom}|{model}|{method}"] = r_
        return r_

    FR = np.sqrt(np.einsum("v,nv->n", W, ((Afull[P[:, 0]] - Afull[P[:, 1]]) ** 2).sum(-1)))
    FRc = np.sqrt(np.einsum("v,nv->n", W, (m_true ** 2)))
    fig[f"pairs|{dom}"] = np.stack([subj[P[:, 0]], subj[P[:, 1]]], 1)
    fig[f"pairmap_true|{dom}"] = m_true
    for m in models:
        Z = np.stack([emb[m][0][k] for k in keys])
        c, dpu = form_params(m, ck[m])
        Sa, Sb = np.exp(Z[P[:, 0], 0]), np.exp(Z[P[:, 1], 0])
        dP = np.linalg.norm(Z[P[:, 0], 1:] - Z[P[:, 1], 1:], axis=1) * dpu
        dF = np.sqrt((Sa - Sb) ** 2 + Sa * Sb * (c * dP) ** 2)
        ctrl[f"{dom}_{m}_c_dpu"] = [c, dpu]
        for meth in DECS + tuple(X.get(m, {})):
            if meth == "size_only":
                Zh = np.broadcast_to(decs[m]["zbar"][None], Ac.shape)
                Ah = pt.size_only(decs[m]["zbar"], Z)
            elif meth in X.get(m, {}):
                Ah, Zh = X[m][meth]
            else:
                Zh = pt.norm_cfg(decs[m][meth].raw(Z))
                Ah = np.exp(Z[:, 0])[:, None, None] * Zh
            add_mesh(m, meth, Ah, Zh, nc)
            if (~nc).any():
                add_mesh(m, meth, Ah, Zh, ~nc)
            mh = pair_maps(Ah, P)
            rp = np.sqrt(np.einsum("v,nv->n", W, mh ** 2))
            ex = {"sp_rms_FR": spearman(rp, FR), "sp_rms_FRc": spearman(rp, FRc), "sp_dF_FR": spearman(dF, FR),
                  "sp_rms_dF": spearman(rp, dF), "mdae_rms_FR_mm": float(np.median(np.abs(rp - FR))),
                  "mdae_rms_FRc_mm": float(np.median(np.abs(rp - FRc))), "mdae_dF_FR_mm": float(np.median(np.abs(dF - FR))),
                  "FR_med_mm": float(np.median(FR))}
            alt = P[:, 2] >= 0
            if alt.any():
                mh2 = pair_maps(Ah, P[alt][:, [0, 2]])
                ex["disc_pair_mm"] = float(np.median(np.median(np.abs(mh[alt] - mh2), 1)))
                same = [(i, j) for i in ix for j in ix if i < j and subj[i] == subj[j]]
                ii, jj = np.asarray(same).T
                ex["disc_mesh_mm"] = float(np.median(np.median(np.linalg.norm(Ah[ii] - Ah[jj], axis=-1), 1)))
            add_pairs(m, meth, mh, ex)
            if meth != "size_only":
                fig[f"pairmap|{dom}|{m}|{meth}"] = mh
    # fits and ICP: they do not depend on the encoder
    FC = fit_configs(dom, keys, ctrl)
    for f in FITS:
        Af, Sf = FC[f]
        Zf = Af / Sf[:, None, None]
        add_mesh("-", f"fit_{f}", Af, Zf, nc & np.isfinite(Sf))
        mh = pair_maps(Af, P)
        add_pairs("-", f"fit_{f}", mh)
        fig[f"pairmap|{dom}|-|fit_{f}"] = mh
    if not icp:
        print(f"[pv-eval] {dom}: {len(keys)} meshes, {len(P)} pairs, {time.time() - t0:.0f}s", flush=True)
        return mesh_rows, pair_rows
    Pm = np.stack([T[s]["P_mm"] for s in subjects])
    tasks = [(dom, keys[a], keys[b], Pm[subj[a]]) for a, b in P[:, :2]]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_icp_task, tasks, chunksize=4)
    D = np.stack([r[0] for r in res])
    ctrl[f"{dom}_icp_points_to_own_mesh_median_mm"] = float(np.median([r[1] for r in res]))
    add_pairs("-", "icp", D)
    fig[f"pairmap|{dom}|-|icp"] = D
    print(f"[pv-eval] {dom}: {len(keys)} meshes, {len(P)} pairs, {time.time() - t0:.0f}s", flush=True)
    return mesh_rows, pair_rows


# ------------------------------------------------------------------------------------------- synthetic

def synthetic(models: list, decs: dict, ck: dict, ctrl: dict) -> list:
    """Held-out sets of the generators (selection: in-sample for the selection), synthetic failure cases and pipeline
    check of Open (zs on the C3F held-out ICT and GNM)."""
    rows = []
    W = pt.weights()

    def per_mesh(model, part, what, D, sel, pairs=False):
        if not sel.any():
            return
        X, Ac, S = D["X"][sel], D["Ac"][sel], D["S"][sel]
        ids = np.unique(D["ident"][sel], return_inverse=True)[1]
        C = counts(ids.max() + 1)
        for meth in DECS:
            if meth == "size_only":
                Zh = np.broadcast_to(decs[model]["zbar"][None], Ac.shape)
                Ah = pt.size_only(decs[model]["zbar"], X)
            else:
                Zh = pt.norm_cfg(decs[model][meth].raw(X))
                Ah = np.exp(X[:, 0])[:, None, None] * Zh
            M = mesh_metrics(Ah, Zh, Ac, S)
            r = {"modello": model, "set": part, "viste": what, "metodo": meth, "n_mesh": int(sel.sum()),
                 "n_identita": int(ids.max() + 1)}
            for k in ("rms", "vmed", "shape"):
                r[k], r[f"{k}_lo"], r[f"{k}_hi"] = med_ci(M[k], C[:, ids])
            if pairs:
                dom, lab = D["domain"][sel], D["label"][sel]
                rng = np.random.default_rng(SEED)
                cand = [(i, j) for i in range(len(X)) for j in range(i + 1, len(X)) if ids[i] != ids[j] and
                        dom[i] == dom[j] and lab[i] != lab[j]]
                Pp = np.asarray([cand[k] for k in np.sort(rng.choice(len(cand), min(N_PAIRS, len(cand)), replace=False))])
                mt = np.linalg.norm(Ac[Pp[:, 0]] - Ac[Pp[:, 1]], axis=-1)
                mh = np.linalg.norm(Ah[Pp[:, 0]] - Ah[Pp[:, 1]], axis=-1)
                Wp = C[:, ids[Pp[:, 0]]] * C[:, ids[Pp[:, 1]]]
                r["n_coppie"] = len(Pp)
                r["r"], r["r_lo"], r["r_hi"] = med_ci(rowwise_pearson(mh, mt), Wp)
                r["mdae"], r["mdae_lo"], r["mdae_hi"] = med_ci(np.median(np.abs(mh - mt), 1), Wp)
            rows.append(r)

    for m in models:
        H = pt.load_set(m, "heldout")
        cl = pt.clean(H)
        per_mesh(m, "held-out (selection)", "neutral without crop", H, cl, pairs=True)
        for d in sorted(set(H["domain"])):
            per_mesh(m, "held-out (selection)", f"neutral without crop, {d}", H, cl & (H["domain"] == d))
        if m == "compact":
            X = pt.load_set(m, "extra")
            per_mesh(m, "held-out", "crop", X, X["label"] == "crop")
            per_mesh(m, "held-out", "expression (rexpr1, GNM)", X, X["label"] == "rexpr1")
            ov = pt.load_set(m, "overlap")
            with np.load(pt.pd_.CALIB_EMB, allow_pickle=True) as z:
                ref = {(str(s), str(t)): r for s, t, r in zip(z["subjects"], z["topologies"], z["Z"])}
            dz = [np.abs(x - ref[(s, t)]).max() for x, s, t in zip(ov["X"], ov["ident"], ov["label"])]
            ctrl["compact_overlap_maxabs_dZ"] = float(max(dz))
            ctrl["compact_overlap_n"] = len(dz)
        else:
            per_mesh(m, "held-out", "crop (neutral)", H, (H["label"] == "crop") & (H["expr"] == "neutral"))
            per_mesh(m, "held-out", "expression, without crop", H, (H["label"] != "crop") & (H["expr"] == "expr"))
            with np.load(OPEN_ZS_C3F, allow_pickle=True) as z:
                if Path(str(z["checkpoint"])).resolve() != ck["open"]:
                    raise SystemExit("calib_paper/open: different checkpoint")
                sub, top, Z = [str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]], np.asarray(z["Z"])
            domain_of = pt.domain_of
            keep = np.asarray([domain_of(s) in ("ict", "gnm") for s in sub])
            tr = pt.compact_truth(sorted({s for s, k in zip(sub, keep) if k}))
            D = pt._rows(Z[keep], [s for s, k in zip(sub, keep) if k], [domain_of(s) for s, k in zip(sub, keep) if k],
                         [t for t, k in zip(top, keep) if k], ["neutral"] * int(keep.sum()), tr)
            per_mesh(m, "C3F held-out ICT+GNM, zs pipeline", "5 variants without crop", D, np.ones(len(D["X"]), bool),
                     pairs=True)
    return rows


# ------------------------------------------------------------------------------------------------ cost

def cost(models: list, decs: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    out = {}
    for m in models:
        x = pt.load_set(m, "heldout")["X"][:1]
        for meth in ("linear", "mlp"):
            ts = []
            for _ in range(300):
                t0 = time.perf_counter()
                pt.decode(decs[m][meth], x)
                ts.append(time.perf_counter() - t0)
            out[f"{m}_{meth}_ms"] = float(np.median(ts[50:]) * 1e3)
    return out


# ------------------------------------------------------------------------------------------------ figures

def plot_maps(path: Path, panels: list, title: str, vmax: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    pt.weights()
    mu, F = pt._W["mu"], pt._W["F"]
    tri = Triangulation(mu[:, 0], mu[:, 1], F)
    fig, ax = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.2))
    for a, (lab, v) in zip(np.atleast_1d(ax), panels):
        h = a.tripcolor(tri, np.nan_to_num(v), shading="gouraud", cmap="magma", vmin=0.0, vmax=vmax)
        a.set_title(lab, fontsize=8)
        a.set_aspect("equal")
        a.axis("off")
    fig.colorbar(h, ax=ax, shrink=0.8, label="mm")
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figures(fig: dict) -> list:
    out = []
    cols = [("compact", "linear", "Compact lin."), ("open", "linear", "Open lin."), ("compact", "mlp", "Compact MLP"),
            ("-", "fit_gnm", "fit GNM"), ("-", "fit_flame2023", "fit FLAME 2023")]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    mu, F = pt._W["mu"], pt._W["F"]
    tri = Triangulation(mu[:, 0], mu[:, 1], F)
    doms = [d for d in CLEAN + ("faceverse",) if f"heat|{d}|compact|linear" in fig]
    vals = [fig.get(f"heat|{d}|{m}|{meth}") for d in doms for m, meth, _ in cols]
    vmax = float(np.nanpercentile(np.concatenate([v for v in vals if v is not None]), 99))
    f, ax = plt.subplots(len(doms), len(cols), figsize=(2.4 * len(cols), 2.8 * len(doms)), squeeze=False)
    for i, d in enumerate(doms):
        for j, (m, meth, lab) in enumerate(cols):
            a = ax[i, j]
            v = fig.get(f"heat|{d}|{m}|{meth}")
            if v is not None:
                h = a.tripcolor(tri, v, shading="gouraud", cmap="magma", vmin=0.0, vmax=vmax)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"{NAME[d]}: {lab}" if i == 0 or j == 0 else lab, fontsize=7)
    f.colorbar(h, ax=ax, shrink=0.6, label="per-vertex error, median across identities (mm)")
    f.savefig(OUT / "heatmaps.png", dpi=130, bbox_inches="tight")
    plt.close(f)
    out.append("heatmaps.png")
    for d in ("hifi3d", "facescape", "faceverse_neutral"):
        if f"pair_r|{d}|compact|linear" not in fig:
            continue
        r = fig[f"pair_r|{d}|compact|linear"]
        ok = np.isfinite(r) & np.isfinite(fig[f"pairmap|{d}|-|fit_gnm"]).all(1) & \
            np.isfinite(fig[f"pairmap|{d}|-|fit_flame2023"]).all(1)
        k = int(np.flatnonzero(ok)[np.argmin(np.abs(r[ok] - np.median(r[ok])))])
        panels = [("true", fig[f"pairmap_true|{d}"][k])] + \
            [(lab, fig[f"pairmap|{d}|{m}|{meth}"][k]) for m, meth, lab in cols if m != "compact" or meth != "mlp"]
        vmax = float(max(np.percentile(v, 99) for _, v in panels))
        name = f"pair_{d}.png"
        plot_maps(OUT / name, panels, f"{NAME[d]}: pair {k} (r Compact lin. = {r[k]:.2f}, domain median "
                                      f"{np.median(r[ok]):.2f}); |a_i - a_j| per vertex, mm", vmax)
        out.append(name)
    return out


# ----------------------------------------------------------------------------------------------- criteria

def criteria(pairs: pd.DataFrame, mesh: pd.DataFrame, method: str = "linear") -> dict:
    out = {}
    for m in ("compact", "open"):
        doms = {}
        for d in CLEAN:
            p = pairs[(pairs["dominio"] == d) & (pairs["modello"] == m)].set_index("metodo")
            q = mesh[(mesh["dominio"] == d) & (mesh["modello"] == m) & (mesh["insieme"] == "nocrop")].set_index("metodo")
            if p.empty:
                continue
            r_l, r_0 = float(p.loc[method, "r"]), float(p.loc["size_only", "r"])
            s_l, s_0 = float(q.loc[method, "shape"]), float(q.loc["size_only", "shape"])
            doms[d] = {"r_linear": r_l, "r_size_only": r_0, "C1": bool(r_l >= 0.5 and r_l - r_0 >= 0.10),
                       "shape_linear_mm": s_l, "shape_size_only_mm": s_0, "shape_ratio": s_l / s_0,
                       "C2": bool(s_l <= 0.8 * s_0)}
            doms[d]["C1_and_C2"] = doms[d]["C1"] and doms[d]["C2"]
        n = sum(v["C1_and_C2"] for v in doms.values())
        out[m] = {"domains": doms, "n_pass": n, "verdict": "works" if n >= 3 else "does not work",
                  "rule": "C1 and C2 on at least 3 of the 4 clean domains (PLAN sec. 4)"}
    return out


# ------------------------------------------------------------------------------------------------ report

def fmt(r, k, nd=2):
    return f"{r[k]:.{nd}f} [{r[f'{k}_lo']:.{nd}f}, {r[f'{k}_hi']:.{nd}f}]"


def report() -> None:
    mesh, pairs = pd.read_csv(OUT / "mesh.csv"), pd.read_csv(OUT / "pairs.csv")
    syn = pd.read_csv(OUT / "synthetic.csv")
    crit, ctrl = json.loads((OUT / "criteria.json").read_text()), json.loads((OUT / "controls.json").read_text())
    L = ["# Per-vertex error maps from the FORMA codes",
         "",
         f"**POST HOC, EXPLORATORY.** Plan `design notes (not included)` (commit <commit>, before the training runs). Generated "
         "by `experiments/pervertex/pv_eval.py` (definitions in the docstring); numbers in `mesh.csv`, `pairs.csv`, `synthetic.csv`, "
         "`criteria.json`, `controls.json`; selection in `selection.json`. Ava-256 descriptive ONLY. 95% percentile CI, "
         f"{N_BOOT} per-subject replicates.", "", "## Preregistered verdict (linear decoder)", ""]
    for m, c in crit.items():
        L.append(f"- **{m}**: {c['verdict']} ({c['n_pass']}/4 clean domains with C1 and C2).")
        for d, v in c["domains"].items():
            L.append(f"  - {NAME[d]}: r {v['r_linear']:.3f} (size only {v['r_size_only']:.3f}) -> C1 "
                     f"{'yes' if v['C1'] else 'no'}; shape {v['shape_linear_mm']:.2f} mm vs {v['shape_size_only_mm']:.2f} "
                     f"(x{v['shape_ratio']:.2f}) -> C2 {'yes' if v['C2'] else 'no'}")
    L += ["", "## 1. Per mesh (5 variants without crop; mm, median [CI])", "",
          "Common share = Σ W ||mean residual of the domain||² / mean Σ W ||residual||² (diagnostic, point): close to 1 = "
          "the error is almost entirely a systematic offset equal for all the meshes of the domain.", "",
          "| domain | model | method | n | weighted RMS | median per-vertex error | shape-only error | common share RMS | "
          "common share shape |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in mesh[mesh["insieme"] == "nocrop"].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_mesh']} | {fmt(r, 'rms')} | "
                 f"{fmt(r, 'vmed')} | {fmt(r, 'shape')} | {r['bias_share_rms']:.2f} | {r['bias_share_shape']:.2f} |")
    L += ["", "## 2. Per pair (different identities, different variants without crop)", "",
          "MdAE = per-vertex median of |m̂ - m| (mm); r = Pearson across the vertices; medians over the pairs.", "",
          "| domain | model | method | pairs | MdAE mm | r |", "|---|---|---|---|---|---|"]
    for _, r in pairs.iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_coppie']} | {fmt(r, 'mdae')} | "
                 f"{fmt(r, 'r', 3)} |")
    L += ["", "### RMS of the decoded difference vs d_F and FR (point, same pairs)", "",
          "| domain | model | method | median FR mm | Spearman(RMS, FR) | Spearman(RMS, centred FR) | Spearman(d_F, FR) | "
          "Spearman(RMS, d_F) | MdAE RMS-FR mm | MdAE RMS-FRc mm | MdAE d_F-FR mm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in pairs[pairs["metodo"].isin(DECS)].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['FR_med_mm']:.2f} | {r['sp_rms_FR']:.3f} | "
                 f"{r['sp_rms_FRc']:.3f} | {r['sp_dF_FR']:.3f} | {r['sp_rms_dF']:.3f} | {r['mdae_rms_FR_mm']:.2f} | "
                 f"{r['mdae_rms_FRc_mm']:.2f} | {r['mdae_dF_FR_mm']:.2f} |")
    L += ["", "## 3. Discretization (mm)", "",
          "`pair` = median_k |m̂(a, b) - m̂(a, b')|, b' same identity in another variant; `mesh` = median_k ||â(s, t) - "
          "â(s, t')|| across variants of the same identity.", "",
          "| domain | model | method | pair | mesh |", "|---|---|---|---|---|"]
    for _, r in pairs[pairs["metodo"].isin(DECS) & pairs["disc_pair_mm"].notna()].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['disc_pair_mm']:.3f} | {r['disc_mesh_mm']:.3f} |")
    L += ["", "## 4. Failure cases: crop (per mesh)", "",
          "| domain | model | method | n | RMS | shape-only error |", "|---|---|---|---|---|---|"]
    for _, r in mesh[mesh["insieme"] == "crop"].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_mesh']} | {fmt(r, 'rms')} | {fmt(r, 'shape')} |")
    L += ["", "## 5. Synthetic: generator held-out sets, synthetic failures, pipeline pass", "",
          "| model | set | views | method | meshes | identities | RMS | shape | r pairs | MdAE pairs |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in syn.iterrows():
        rr = fmt(r, "r", 3) if pd.notna(r.get("r")) else "-"
        md = fmt(r, "mdae") if pd.notna(r.get("mdae")) else "-"
        L.append(f"| {r['modello']} | {r['set']} | {r['viste']} | {r['metodo']} | {r['n_mesh']} | {r['n_identita']} | "
                 f"{fmt(r, 'rms')} | {fmt(r, 'shape')} | {rr} | {md} |")
    L += ["", "## 6. Cost and checks", "", "```", json.dumps(ctrl, indent=1), "```", "",
          "Figures: `heatmaps.png` (per-vertex error, median across identities), `pair_<domain>.png` (one pair per domain, "
          "same scale in mm).", ""]
    old = (OUT / "results.md").read_text() if (OUT / "results.md").exists() else ""
    keep = old[old.index("## Lettura"):] if "## Lettura" in old else "## Lettura\n\n(to be written)\n"
    (OUT / "results.md").write_text("\n".join(L) + "\n" + keep)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--domains", default=",".join(DOMAINS))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        report()
        return
    import cgt
    cn = cgt.Canon()
    models = ["compact", "open"]
    decs = {m: pt.load_decoders(m) for m in models}
    ck = checkpoints()
    ctrl, fig, M, Pr = {"checkpoints": {m: str(v) for m, v in ck.items()}}, {}, [], []
    for d in a.domains.split(","):
        mr, pr = evaluate_domain(d, models, decs, ck, cn, a.workers, ctrl, fig)
        M += mr
        Pr += pr
    mesh, pairs = pd.DataFrame(M), pd.DataFrame(Pr)
    mesh.to_csv(OUT / "mesh.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    pd.DataFrame(synthetic(models, decs, ck, ctrl)).to_csv(OUT / "synthetic.csv", index=False)
    ctrl["decoder_cost_cpu_1thread"] = cost(models, decs)
    ctrl["encoder_cost_reference"] = ("not re-measured: experiments/runs/evidence/cost_comparison(_ext), ours with GPU operators "
                                      "bk32 283 ms per mesh (Xeon 8168 + V100), commit <commit>")
    (OUT / "criteria.json").write_text(json.dumps(criteria(pairs, mesh), indent=1) + "\n")
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / "fig_data.npz", **{k: np.asarray(v) for k, v in fig.items()})
    ctrl["figures"] = figures(fig)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    report()


if __name__ == "__main__":
    main()

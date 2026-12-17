#!/usr/bin/env python3
"""emb_dim, second part (POST HOC; (2) EXPLORATORY): checks on the ground truth of the t-SNE, linear probe of the domain,
projection of the codes on the PCA subspace of the synthetic held-out with reference k fixed on validation,
eigenvalues of GNM and FLAME 2023 Open on the canonical FR region. Imports from ``ed.py`` (unchanged, commit <commit>).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py gt          (ed2.sbatch; READS THE GT, Ava too)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py probe       (t-SNE of the ground truth and probe)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py hval --workers 16    (2: validation ONLY, k_ref)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py hava --workers 16    (2: Ava, after the commit of k_ref)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py eig         (3)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/emb_dim/ed2.py fig | report | selftest

Outputs with prefix ``ed2_`` in this folder; per-subject cache in ``cache/`` (not versioned).

(1) Ground truth. Per identity (``train_fr_sr.factor``, v3_work/canonical_gt/train_fr_sr.py:68-78, the cgt chain that makes the
GT): a = FR configuration in mm after ``Canon.rigid_robust`` (1,478 points of the unified region), z = (a - c) / S the
unit-size pre-shape of SR. ``factor`` already returns sqrt(w) a and sqrt(w) z; here divided by sqrt(A)
(``Canon.distances``, cgt.py:173-178), i.e. multiplied by sqrt(W) with W normalized area weights: the Euclidean distance between
vectors = FR (mm) and SR (d_P). Points: development ``cgt.native_points`` (pool of the view), FaMoS TEST (registered neutrals,
``stage_eval`` of train_fr_sr.py:270-283), Ava-256 ``ava_gt.load`` + frame u = 1, R = I, t = 0 (ava_gt.py:216, 231).
Check: FR and SR recomputed = saved GT matrices (difference relative to the maximum <= 1e-5: float32). Every mesh of the
SAME 200 per domain of the t-SNE of ed.py (same draw, checked on S) takes the configuration of its
identity: the GT is per identity, so the variants / scans of the same person coincide (FaMoS: 15 distinct
points). t-SNE with the same parameters as ed.py; in the GT panels ONE point per identity (the identities of the 200 meshes
per domain: 91 / 86 / 95 / 15 / 132), because the duplicates form artificial clusters.
Probe of the domain (5 classes), after the internal review of ed2 (the accuracy of the GT depended on the BLAS threads and on the
fold split): threadpool_limits(1) in every process; StandardScaler -> PCA(n, covariance_eigh: same eigenvalues as the SVD, predictions not
identical; the SVD gesdd does not converge on some splits of a GT, it depends on the node: ``pcaeq``) -> LogisticRegression(L2, C = 1,
multinomial lbfgs, max_iter 5000), all estimated inside the fold; n in ``N_PCAS`` (curve); StratifiedGroupKFold(5,
shuffle) per identity (domain + id: no identity in both train and test), repeated ``N_REP`` times with seeds SEED + r:
mean and [min, max] across the repetitions. Two levels: ``mesh`` (the 1,000 meshes of the t-SNE, the GT repeated per mesh of the
same identity) and the identity level (419 rows: u = centroid of the drawn meshes of the identity, GT without duplicates).
Input: u of Compact s1 and DGCNN-Open s1 (256), z GT and a GT (4,434). Out-of-fold balanced accuracy; 95% percentile
CI (repetition r = 0) from 1,000 bootstrap replicates of the identities within every domain; chance = 1/5; OOF
confusion matrix (r = 0, n = 64). The StandardScaler standardizes every coordinate: for the GT it changes the metric (it is no longer
the area-weighted one of FR / SR), identical for all the inputs.

(2) Synthetic subspace (EXPLORATORY). PCA of the codes u on the synthetic held-out of the training generators: Compact
1,500 views, Open ``massive_eval/calib/open.npz`` and DGCNN-Open ``posthoc/units_audit/dg_heldout.npz``
on the neutral views. d_P truncated to the first k axes (``ed.dP_trunc``), k in ``KS`` and full (256); Spearman with SR on the
rows, replicates and seeds of the chain (cache of ed.py, = ``ma.load``), paired difference k - full. RULE (written and
committed before computing): per model, k_ref = the smallest k in KS with mean over the 4 validation domains
(HIFI3D, FaceScape, FaceVerse, FaMoS; equal weights) of rho(k) / rho(full) >= 0.95 (point estimates); if none,
k_ref = full. ``hval`` computes ONLY the validation and writes ``ed2_k_ref.json``; ``hava`` starts only if that file is
committed and unchanged. v2 (files ``_v2``): held-out of Open and DGCNN-Open without the crop views (47 of 288
neutral ones, flagged by the internal review of <commit>), same rule and same procedure in two commits; v1 stays as committed. NOTE: for Compact and Open the held-out curve on Ava (m = 4..32) is already in ``trunc.csv`` of
commit <commit>: the blindness holds fully only for DGCNN-Open.

(3) GNM Head v3.0 and FLAME 2023 Open on the canonical FR region: mean and whole bases (+1 sigma, ``ma_fits.full_model``)
brought onto the 1,478 points with ``Space.linear`` and into the frame of GT-F (``Canon.to_F``, linear part u R), prior N(0, I).
Covariance C = W^{1/2} B B^T W^{1/2} (W normalized): eigenvalues = those of G = B^T diag(W) B (k x k), mm^2; sum =
expected FR^2 from the mean without alignment. Variant ``senza_rigide`` (without rigid directions): the 6 rigid directions
linearized on the mean (translations, rotations around the weighted centroid) removed from the bases (W-orthogonal projection),
first order of the least-squares rigid alignment (not that of the GT). Variant ``empirica_rigid_robust`` (empirical; the one to use in the comparison with FR and
with the codes): ``N_EIG`` samples from the prior (seed SEED) aligned with ``Canon.rigid_robust`` as the GT (cgt.py:113),
weighted PCA of the aligned configurations. m90/m95/m99, PR; comparison with ``mm3d.json`` (region of the fit, not weighted).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import ed

THIS, REPO, CACHE, SEED = ed.THIS, ed.REPO, ed.CACHE, ed.SEED
LAB, LAB2 = "POST HOC, DESCRIPTIVE", "POST HOC, EXPLORATORY"
VIEWS, VAL = ed.VIEWS, ("hifi3d", "facescape", "faceverse", "famos")
KS = (4, 8, 12, 16, 24, 32)
HELD = {**ed.HELD, ed.DG: REPO / "experiments/runs/evidence/posthoc/units_audit/dg_heldout.npz"}
V2 = "_v2"                                        # v2: held-out of Open and DGCNN-Open without the crop views (internal review of <commit>)
KREF, KREF_V1 = THIS / f"ed2_k_ref{V2}.json", THIS / "ed2_k_ref.json"      # v1: committed in <commit>, with the crops
RULE = ("per model, k_ref = the smallest k in (4, 8, 12, 16, 24, 32) with mean over the 4 validation domains (HIFI3D, "
        "FaceScape, FaceVerse, FaMoS; equal weights) of rho(k) / rho(full) >= 0.95 (point estimates, PCA of the synthetic "
        "held-out); if none, k_ref = full (256)")
N_PCA, C_L2 = 64, 1.0                            # n of the main table of the probe
N_PCAS, N_REP = (16, 32, 64, 128, 192, 256), 20
N_EIG = 4000                                      # samples from the prior for the empirical variant of the eigenvalues
INPUTS = {"u|factorized_s1234": "u Compact s1", f"u|{ed.DG}": "u DGCNN-Open s1", "zgt": "z GT (pre-shape, SR)",
          "agt": "a GT (FR, mm)"}
GT_SET = {"hifi3d": "hifi3d", "facescape": "facescape", "faceverse": "faceverse", "famos": "famos_test",
          "ava256": "ava256_eval"}


def git_commit() -> str:
    """HEAD, with ``-dirty`` if the code of this folder (ed.py, ed2.py, ed2.sbatch) is not committed."""
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *(str(THIS / f) for f in
                        ("ed.py", "ed2.py", "ed2.sbatch"))], capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() or "?") + ("-dirty" if d else "")


# ---------------------------------------------------------------------------------------------- (1) ground truth

def picks() -> tuple[dict, dict]:
    """The 200 meshes per domain of the t-SNE of ed.py (same draw), checked against the S of cache/tsne.npz."""
    rng = np.random.default_rng(SEED)
    P = {}
    for v in VIEWS:
        with np.load(CACHE / f"{v}.npz") as z:
            P[v] = {k: z[k] for k in ("P_subj", "P_S", *(f"P|{p}" for p in ed.MODELS))}
    pick = {v: np.sort(rng.choice(len(P[v][f"P|{ed.DG}"]), min(ed.TSNE_N, len(P[v][f"P|{ed.DG}"])), replace=False))
            for v in VIEWS}
    with np.load(CACHE / "tsne.npz") as z:
        S0 = z["S"]
    if not np.array_equal(np.concatenate([P[v]["P_S"][pick[v]] for v in VIEWS]), S0):
        raise SystemExit("draw different from that of the t-SNE of ed.py")
    return pick, P


def gt_configs() -> None:
    """a and z weighted per identity (cache/ed2_gt_<domain>.npz) and check against the saved GT matrices."""
    for p in ("v3_work/unified_gt", "v3_work/canonical_gt", "experiments/ava256"):
        sys.path.insert(0, str(REPO / p))
    import cgt
    import train_fr_sr as tfs
    cn = cgt.Canon()
    sA = np.sqrt(cn.sp.A)
    ctrl = {"label": LAB, "commit": git_commit()}
    for v in VIEWS:
        if v == "ava256":
            import ava_gt
            data = ava_gt.load()
            iv = np.flatnonzero(data["valid"])
            cn.frames["ava256"] = {"u": ava_gt.U_MM, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
            F = tfs.factor(cn, "ava256", data["P"][iv])
            ids = [data["caps"][i]["view_id"] for i in iv]
            gdir = ava_gt.ac.GT_DIR
        elif v == "famos":
            import famos_common as fc
            nat = cgt.native_points("famos", cn)
            F = tfs.factor(cn, "famos", nat["P"])
            te = np.flatnonzero(nat["split"] == "test")
            F = {k: x[te] for k, x in F.items()}
            ids = [fc.view_id(nat["ids"][i]) for i in te]
            gdir = tfs.EVAL_DIR
        else:
            nat = cgt.native_points(v, cn)
            F = tfs.factor(cn, nat["domain"], nat["P"])
            ids = list(nat["ids"])
            gdir = tfs.EVAL_DIR
        A, Zs = F["A"].astype(np.float64) / sA, F["Z"].astype(np.float64) / sA
        c = {}
        for kind, X in (("fr", A), ("sr", Zs)):
            p = gdir / f"{GT_SET[v]}_{kind}.npz"
            unit = json.loads(p.with_suffix(".json").read_text())
            with np.load(p) as z:
                names = [str(s) for s in z["names"]]
                D0 = z["D_orig"].astype(np.float64) * float(unit["mm_per_unit" if kind == "fr" else "dP_per_unit"])
            pos = {s: k for k, s in enumerate(ids)}
            ii = np.asarray([pos[s] for s in names])
            Y = X[ii]
            D = np.sqrt(np.clip((Y ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * Y @ Y.T, 0, None))
            np.fill_diagonal(D, 0.0)
            c[kind] = {"file": str(p.relative_to(REPO)), "n": len(names), "max_rel": float(np.abs(D - D0).max() / D0.max())}
            if not c[kind]["max_rel"] <= 1e-5:
                raise SystemExit(f"{v} {kind}: configurations different from the saved GT {c[kind]}")
        ctrl[v] = c
        np.savez(CACHE / f"ed2_gt_{v}.npz", ids=np.asarray(ids), a=A, z=Zs)
        print(f"[ed2] gt {v}: {c}", flush=True)
    ed.write(THIS / "ed2_controls_gt.json", json.dumps(ctrl, indent=1) + "\n")


def probe_inputs() -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """{input: X (1,000, d)}, domain, group (domain|identity), checks; the meshes of ``picks``."""
    pick, P = picks()
    X = {k: [] for k in INPUTS}
    dom, grp, miss = [], [], {}
    for v in VIEWS:
        k = pick[v]
        subj = P[v]["P_subj"][k].astype(str)
        for pre in ("factorized_s1234", ed.DG):
            X[f"u|{pre}"].append(P[v][f"P|{pre}"][k][:, 1:])
        with np.load(CACHE / f"ed2_gt_{v}.npz") as z:
            pos = {str(s): i for i, s in enumerate(z["ids"])}
            miss[v] = sorted(set(subj) - set(pos))
            if miss[v]:
                raise SystemExit(f"{v}: identities without GT {miss[v][:3]}")
            ii = np.asarray([pos[s] for s in subj])
            X["zgt"].append(z["z"][ii])
            X["agt"].append(z["a"][ii])
        dom += [v] * len(k)
        grp += [f"{v}|{s}" for s in subj]
    info = {v: {"n_mesh": int(len(pick[v])), "n_identita": int(len(set(P[v]["P_subj"][pick[v]])))} for v in VIEWS}
    return {k: np.concatenate(x) for k, x in X.items()}, np.asarray(dom), np.asarray(grp), info


def levels(X: dict, y: np.ndarray, g: np.ndarray) -> dict:
    """``mesh``: the 1,000 rows; identity level: one row per identity (u = centroid of the drawn meshes, GT without
    duplicates: the rows of the same identity are identical)."""
    ug, first, inv = np.unique(g, return_index=True, return_inverse=True)
    cnt = np.bincount(inv)
    Xi = {}
    for k, x in X.items():
        s = np.zeros((len(ug), x.shape[1]))
        np.add.at(s, inv, x)
        Xi[k] = s / cnt[:, None]
    for k in ("zgt", "agt"):                     # GT: the row itself (the mean would add rounding)
        Xi[k] = X[k][first]
        if not np.array_equal(Xi[k][inv], X[k]):
            raise SystemExit(f"{k}: rows of the same identity differ")
    return {"mesh": {"X": X, "y": y, "g": g}, "identita": {"X": Xi, "y": y[first], "g": ug}}


_PJ: dict = {}


def _limit() -> None:
    from threadpoolctl import threadpool_limits
    _PJ["tl"] = threadpool_limits(limits=1)          # BLAS / OpenMP single-threaded: result independent of the node


def _oof(task: tuple) -> tuple:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k, lev, npca, r = task
    D = _PJ["L"][lev]
    X, y, g = D["X"][k], D["y"], D["g"]
    pred = np.empty(len(y), dtype=y.dtype)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r).split(X, y, g):
        m = make_pipeline(StandardScaler(), PCA(n_components=npca, svd_solver="covariance_eigh"),
                          LogisticRegression(C=C_L2, penalty="l2", max_iter=5000))
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return task, pred


def boot_bacc(y, pred, g, seed: int = SEED, n_boot: int = ed.N_BOOT) -> np.ndarray:
    """Balanced accuracy per replicate: identities resampled with replacement within every domain."""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    rows = {v: {s: np.flatnonzero(g == s) for s in np.unique(g[y == v])} for v in np.unique(y)}
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([np.concatenate([r[s] for s in rng.choice(list(r), len(r))]) for r in rows.values()])
        out.append(balanced_accuracy_score(y[idx], pred[idx]))
    return np.asarray(out)


def probe(workers: int) -> None:
    import multiprocessing as mp
    from sklearn.manifold import TSNE
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    _limit()
    X, y, g, info = probe_inputs()
    _PJ["L"] = L = levels(X, y, g)
    tasks = [(k, lev, n, r) for k in INPUTS for lev in L for n in N_PCAS for r in range(N_REP)]
    with mp.get_context("fork").Pool(workers, initializer=_limit) as pool:
        P = dict(pool.map(_oof, tasks, chunksize=1))
    R, Cm = [], []
    for k, lab in INPUTS.items():
        for lev, D in L.items():
            for n in N_PCAS:
                acc = np.asarray([balanced_accuracy_score(D["y"], P[(k, lev, n, r)]) for r in range(N_REP)])
                lo, hi = np.percentile(boot_bacc(D["y"], P[(k, lev, n, 0)], D["g"]), [2.5, 97.5])
                R.append({"label": LAB, "input": k, "descrizione": lab, "livello": lev, "n_pca": n,
                          "dim": int(D["X"][k].shape[1]), "n": int(len(D["y"])), "media": float(acc.mean()),
                          "min": float(acc.min()), "max": float(acc.max()), "acc_r0": float(acc[0]), "lo_r0": float(lo),
                          "hi_r0": float(hi), "caso": 1.0 / len(VIEWS)})
                if n == N_PCA:
                    M = confusion_matrix(D["y"], P[(k, lev, n, 0)], labels=list(VIEWS))
                    Cm += [{"input": k, "livello": lev, "vero": v, **{f"pred_{w}": int(M[i, j]) for j, w in enumerate(VIEWS)}}
                           for i, v in enumerate(VIEWS)]
                print(f"[ed2] probe {k} {lev} pca {n}: media {acc.mean():.3f} [{acc.min():.3f}, {acc.max():.3f}]", flush=True)
    # direction: per level and n, the worst repetition of the codes against the best of the GT
    dirz = {}
    for lev in L:
        for n in N_PCAS:
            q = [r for r in R if r["livello"] == lev and r["n_pca"] == n]
            u_min = min(r["min"] for r in q if r["input"].startswith("u|"))
            gt_max = max(r["max"] for r in q if not r["input"].startswith("u|"))
            um = min(r["media"] for r in q if r["input"].startswith("u|"))
            gm = max(r["media"] for r in q if not r["input"].startswith("u|"))
            dirz[f"{lev}|{n}"] = {"u_min": u_min, "gt_max": gt_max, "u_sopra_gt": bool(u_min > gt_max),
                                  "margine_estremi": u_min - gt_max, "u_media_min": um, "gt_media_max": gm,
                                  "margine_medie": um - gm}
    Li = L["identita"]
    ts = {"dominio": np.asarray([s.split("|")[0] for s in Li["g"]])}
    for k in INPUTS:                             # all the inputs at one point per identity (419)
        ts[k] = TSNE(n_components=2, perplexity=ed.TSNE_PERP, init="pca", learning_rate="auto", metric="euclidean",
                     random_state=SEED).fit_transform(Li["X"][k])
    np.savez(CACHE / "ed2_tsne_gt.npz", **ts)
    ed.write_csv(THIS / "ed2_probe.csv", R)
    ed.write_csv(THIS / "ed2_probe_confusion.csv", Cm)
    ed.write(THIS / "ed2_probe.json", json.dumps({
        "label": LAB, "commit": git_commit(), "campione": info, "n": {lev: int(len(D["y"])) for lev, D in L.items()},
        "pipeline": f"StandardScaler -> PCA(n in {list(N_PCAS)}, covariance_eigh) -> LogisticRegression(L2, C={C_L2}, lbfgs "
                    "multinomial, max_iter 5000), estimated inside the fold; threadpool_limits(1)",
        "cv": f"StratifiedGroupKFold(5, shuffle), groups = domain|identity, {N_REP} repetitions, seeds {SEED}..{SEED + N_REP - 1}",
        "ic": f"repetition 0: bootstrap of the identities within domain, 1000, seed {SEED}, percentile",
        "scaler": "the StandardScaler changes the metric of the GT (standardized coordinates, no longer area-weighted)",
        "caso": 1.0 / len(VIEWS), "direzione": dirz,
        "tsne": {"perplexity": ed.TSNE_PERP, "init": "pca", "learning_rate": "auto", "seme": SEED,
                 "points": "one point per identity (419), codes = centroid of u", "metric": "Euclidean on u, sqrt(W) z and sqrt(W) a (= d_P, SR and FR in mm)"}},
        indent=1) + "\n")


def _eq(task: tuple) -> dict:
    """The same split with PCA covariance_eigh (the one used) and SVD gesdd (``full``): eigenvalues, predictions."""
    import socket
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k, lev, npca, r = task
    D = _PJ["L"][lev]
    X, y, g = D["X"][k], D["y"], D["g"]
    pe, pf = np.empty(len(y), dtype=y.dtype), np.empty(len(y), dtype=y.dtype)
    fail, dev = 0, 0.0
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r).split(X, y, g):
        me = make_pipeline(StandardScaler(), PCA(n_components=npca, svd_solver="covariance_eigh"),
                           LogisticRegression(C=C_L2, penalty="l2", max_iter=5000)).fit(X[tr], y[tr])
        pe[te] = me.predict(X[te])
        try:
            mf = make_pipeline(StandardScaler(), PCA(n_components=npca, svd_solver="full"),
                               LogisticRegression(C=C_L2, penalty="l2", max_iter=5000)).fit(X[tr], y[tr])
            pf[te] = mf.predict(X[te])
            ve, vf = me[1].explained_variance_, mf[1].explained_variance_
            dev = max(dev, float(np.max(np.abs(ve - vf)) / vf[0]))
        except np.linalg.LinAlgError:
            fail += 1
            pf[te] = pe[te]                      # fold without SVD: comparison only on the others
    return {"input": k, "livello": lev, "n_pca": npca, "divisione": r, "host": socket.gethostname(),
            "gesdd_fold_falliti": fail, "acc_eigh": float(balanced_accuracy_score(y, pe)),
            "acc_svd": float(balanced_accuracy_score(y, pf)), "predizioni_different": int((pe != pf).sum()),
            "autovalori_scarto_rel_max": dev}


def pcaeq(workers: int) -> None:
    """Equivalence check of the PCA solvers on all the splits of the probe (``ed2_pca_equiv.csv``)."""
    import multiprocessing as mp
    _limit()
    X, y, g, _ = probe_inputs()
    _PJ["L"] = L = levels(X, y, g)
    tasks = [(k, lev, n, r) for k in INPUTS for lev in L for n in N_PCAS for r in range(N_REP)]
    with mp.get_context("fork").Pool(workers, initializer=_limit) as pool:
        R = pool.map(_eq, tasks, chunksize=1)
    for x in R:
        x["dacc_eigh_meno_svd"] = x["acc_eigh"] - x["acc_svd"]
    q = {(r["input"], r["livello"], r["n_pca"]): r for r in
                     __import__("pandas").read_csv(THIS / "ed2_probe.csv").to_dict("records")}
    for k, lev, n in {(x["input"], x["livello"], x["n_pca"]) for x in R}:     # eigh mean = ed2_probe.csv
        m = np.mean([x["acc_eigh"] for x in R if (x["input"], x["livello"], x["n_pca"]) == (k, lev, n)])
        if abs(m - q[(k, lev, n)]["media"]) > 1e-12:
            raise SystemExit(f"{k} {lev} {n}: eigh mean {m} different from ed2_probe.csv {q[(k, lev, n)]['media']}")
    ed.write_csv(THIS / "ed2_pca_equiv.csv", R)
    print(f"[ed2] pcaeq: gesdd fails in {sum(x['gesdd_fold_falliti'] > 0 for x in R)} splits", flush=True)


# ---------------------------------------------------------------------------------------------- (2) synthetic subspace

def held_basis() -> tuple[dict, dict]:
    ce = json.loads((THIS / "controls_extract.json").read_text())
    V, info = {}, {}
    for pre, p in HELD.items():
        with np.load(p, allow_pickle=True) as z:
            Z, ck = np.asarray(z["Z"], np.float64), Path(str(z["checkpoint"]))
            if "expr" in z.files:
                keep = (np.asarray([str(x) for x in z["expr"]]) == "neutral") & \
                    (np.asarray([str(x) for x in z["label"]]) != "crop")
                subj, dom = np.asarray([str(x) for x in z["key"]]), np.asarray([str(x) for x in z["domain"]])
            else:
                keep = np.asarray([str(x) for x in z["topologies"]]) != "crop"
                subj = np.asarray([str(x) for x in z["subjects"]])
                dom = np.asarray(["bfm|ict|gnm (fact_calib)"] * len(subj))       # domain not saved in the file
        want = ce["hifi3d"]["models"][pre]["checkpoint"]
        if ck.resolve() != Path(want).resolve() or not np.isfinite(Z[keep]).all():
            raise SystemExit(f"{pre}: held-out with checkpoint {ck} (development {want}) or not finite")
        V[pre] = ed.pca(Z[keep][:, 1:])[2]
        info[pre] = {"file": str(p.relative_to(REPO)), "n_viste_totali": int(len(Z)), "n_viste_usate": int(keep.sum()),
                     "n_identita": int(len(set(subj[keep]))), "domains": sorted(set(dom[keep])),
                     "filtro": "neutral without crop" if pre != "factorized_s1234" else "without crop"}
    return V, info


def trunc_views(views: tuple, workers: int) -> tuple[list, dict]:
    sys.path.insert(0, str(REPO / "experiments/full_matrix"))
    import fm_eval as fm
    from scipy.stats import spearmanr
    ce = json.loads((THIS / "controls_extract.json").read_text())
    Vb, info = held_basis()
    out = []
    for v in views:
        with np.load(CACHE / f"{v}.npz") as z:
            C = {k: z[k] for k in z.files}
        cols, meta = {}, {}
        for pre in ed.MODELS:
            dm = ed.dP_trunc(C[f"Z|{pre}"], C["ia"], C["ib"], Vb[pre], KS + (256,), ce[v]["models"][pre]["dp_per_unit"])
            for k in KS + (256,):
                cols[f"{pre}|{k}"], meta[f"{pre}|{k}"] = dm[k], (pre, k)
        names = list(cols)
        V = fm.replicas(cols, {"fr": C["sr"], "sr": C["sr"]}, C["sa"], C["sb"], list(C["counts"]),
                        {("nocrop", "-"): np.arange(len(C["ia"]))}, names, workers)[:, 0, 1]
        mi = {c: i for i, c in enumerate(names)}
        for c in names:
            pre, k = meta[c]
            x, full = V[:, mi[c]], V[:, mi[f"{pre}|256"]]
            if abs(x[0] - spearmanr(cols[c], C["sr"]).correlation) > 1e-12:
                raise SystemExit(f"{v} {c}: replicate 0 different from the point Spearman")
            lo, hi = fm.ci(x)
            dlo, dhi = fm.ci(x - full)
            out.append({"label": LAB2, "dominio": v, "modello": ed.MODELS[pre], "colonna": pre, "k": k,
                        "rho": float(x[0]), "lo": lo, "hi": hi, "rel": float(x[0] / full[0]), "delta": float(x[0] - full[0]),
                        "delta_lo": dlo, "delta_hi": dhi, "n_righe": int(len(C["ia"])), "seme": ce[v]["seme"]})
        print(f"[ed2] {v}: fatto", flush=True)
    return out, info


def hval(workers: int) -> None:
    import pandas as pd
    if KREF.exists():
        raise SystemExit(f"{KREF.name} already exists: k_ref is fixed once")
    R, info = trunc_views(VAL, workers)
    ed.write_csv(THIS / f"ed2_trunc_val{V2}.csv", R)
    T = pd.DataFrame(R)
    kref, curve = {}, {}
    for pre in ed.MODELS:
        m = T[T["colonna"] == pre].groupby("k")["rel"].mean()
        curve[pre] = {int(k): float(x) for k, x in m.items()}
        ok = [k for k in KS if m[k] >= 0.95]
        kref[pre] = int(min(ok)) if ok else 256
    ed.write(KREF, json.dumps({"label": LAB2, "regola": RULE, "k_ref": kref, "media_rel_validazione": curve,
                               "held_out": info, "codice": git_commit(),
                               "fonte": f"ed2_trunc_val{V2}.csv"}, indent=1) + "\n")
    print(f"[ed2] k_ref {kref}", flush=True)


def hava(workers: int) -> None:
    r = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %ci", "--", str(KREF.relative_to(REPO))],
                       capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(KREF.relative_to(REPO))],
                       capture_output=True, text=True).stdout.strip()
    if not r or d:
        raise SystemExit(f"{KREF.name} not committed or modified ({r!r}, {d!r}): Ava is not computed")
    R, _ = trunc_views(("ava256",), workers)
    kref = json.loads(KREF.read_text())["k_ref"]
    for x in R:
        x["k_ref"] = bool(x["k"] == kref[x["colonna"]])
    ed.write_csv(THIS / f"ed2_trunc_ava{V2}.csv", R)
    ed.write(THIS / f"ed2_ava_after{V2}.json", json.dumps({"k_ref_commit": r, "codice": git_commit()}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- (3) canonical eigenvalues

def rigid_basis(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """6 rigid directions linearized on M (v, 3), W-orthonormal: (6, v, 3)."""
    c = W @ M
    G = [np.broadcast_to(e, M.shape).copy() for e in np.eye(3)] + [np.cross(e, M - c) for e in np.eye(3)]
    Q = []
    for x in G:
        for q in Q:
            x = x - np.sum(W[:, None] * x * q) * q
        Q.append(x / np.sqrt(np.sum(W[:, None] * x * x)))
    return np.stack(Q)


def eig() -> None:
    for p in ("experiments/mm_agreement", "v3_work/canonical_gt"):
        sys.path.insert(0, str(REPO / p))
    import cgt
    import ma_fits
    cn = cgt.Canon()
    W = cn.W
    old = {r["modello"]: r for r in json.loads((THIS / "mm3d.json").read_text())["models"]}
    rows = []
    for m in ("gnm", "flame2023"):
        fm_ = ma_fits.full_model(m)
        M0, Bm = cn.sp.linear(fm_["dom"], {"V": fm_["V"], "basis": fm_["B"]})
        M0F = cn.to_F(fm_["dom"], M0[None])[0]
        B = cn.to_F(fm_["dom"], M0[None] + Bm) - M0F[None]          # linear part u R: (k, 1478, 3) mm
        Q = rigid_basis(M0F, W)
        for var, Bv in (("completa", B), ("senza_rigide", B - np.einsum("kr,rvd->kvd", np.einsum(
                "v,kvd,rvd->kr", W, B, Q), Q))):
            G = np.einsum("v,kvd,lvd->kl", W, Bv, Bv)
            lam = np.sort(np.clip(np.linalg.eigvalsh(G), 0, None))[::-1]
            st = ed.spectrum_stats(lam)
            rows.append({"label": LAB, "modello": m, "variant": var, "k_id": int(B.shape[0]), "points": int(B.shape[1]),
                         "frame": fm_["dom"], "rms_fr_prior_mm": float(np.sqrt(lam.sum())), **st,
                         "mm3d_m90": old[m]["m90"], "mm3d_m95": old[m]["m95"], "mm3d_m99": old[m]["m99"],
                         "mm3d_PR": old[m]["PR"], "lambda_norm": (lam / lam.sum()).tolist()})
            print(f"[ed2] {m} {var}: {st}, RMS {rows[-1]['rms_fr_prior_mm']:.2f} mm", flush=True)
        # empirical: samples from the prior aligned as the GT (rigid_robust towards mu), weighted PCA of the configurations
        beta = np.random.default_rng(SEED).standard_normal((N_EIG, B.shape[0]))
        a = cn.rigid_robust(M0F[None] + np.einsum("nk,kvd->nvd", beta, B))["a"]
        Y = (np.sqrt(W)[None, :, None] * (a - a.mean(0))).reshape(N_EIG, -1)
        lam = np.linalg.svd(Y, compute_uv=False) ** 2 / (N_EIG - 1)
        st = ed.spectrum_stats(lam)
        rows.append({"label": LAB, "modello": m, "variant": "empirica_rigid_robust", "k_id": int(B.shape[0]),
                     "points": int(B.shape[1]), "frame": fm_["dom"], "n_campioni": N_EIG, "seme": SEED,
                     "rms_fr_prior_mm": float(np.sqrt(lam.sum())), **st, "mm3d_m90": old[m]["m90"],
                     "mm3d_m95": old[m]["m95"], "mm3d_m99": old[m]["m99"], "mm3d_PR": old[m]["PR"],
                     "lambda_norm": (lam[:B.shape[0]] / lam.sum()).tolist()})
        print(f"[ed2] {m} empirica_rigid_robust: {st}, RMS {rows[-1]['rms_fr_prior_mm']:.2f} mm", flush=True)
    ed.write(THIS / "ed2_eig.json", json.dumps({"label": LAB, "commit": git_commit(),
                                                "definition": "eigenvalues of B^T diag(W) B, B = whole identity bases "
                                                "(+1 sigma) on the 1,478 canonical points, frame GT-F, W normalized; "
                                                "senza_rigide: the 6 rigid directions linearized on the mean removed (first-order LS rigid alignment); "
                                                "empirica_rigid_robust (TO BE USED in the comparisons): N_EIG samples from the prior, "
                                                "seed SEED, Canon.rigid_robust as the GT, weighted PCA",
                                                "models": rows}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- figures and report

def fig() -> None:
    plt, matplotlib, W = ed.style()
    with np.load(CACHE / "ed2_tsne_gt.npz") as z:
        tg = {k: z[k] for k in z.files}
    # all the panels: one point per identity (419; codes = centroid of u of the drawn meshes)
    panels = (("Compact $u$", tg["u|factorized_s1234"], tg["dominio"]), ("DGCNN-Open $u$", tg[f"u|{ed.DG}"], tg["dominio"]),
              ("GT $z$ (SR)", tg["zgt"], tg["dominio"]), ("GT $a$ (FR)", tg["agt"], tg["dominio"]))
    fig, axs = plt.subplots(2, 2, figsize=(W, 3.2))
    for ax, (t, Y, d) in zip(axs.ravel(), panels):
        for v in VIEWS:
            k = d == v
            ax.scatter(Y[k, 0], Y[k, 1], s=2.0, lw=0, color=ed.DCOL[v], label=ed.DOMAIN[v], rasterized=True)
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.4)
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=3, markerscale=2.5, handletextpad=0.1, columnspacing=0.8, frameon=False)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.14, hspace=0.18, wspace=0.08)
    ed.save(fig, "ed2_fig_tsne_gt")
    plt.close(fig)


def report() -> None:
    import pandas as pd

    def src(path, i):
        return f"{path}:{i + 2}"
    pj = json.loads((THIS / "ed2_probe.json").read_text())
    ej = json.loads((THIS / "ed2_eig.json").read_text())
    L = ["## Notes ed2: ground truth, synthetic subspace, canonical eigenvalues (generated by `ed2.py report`)", "",
         f"Code `ed2.py` (definitions in the docstring), `ed2.sbatch`. Figure `ed2_fig_tsne_gt.{{pdf,png}}`: all the "
         f"panels at one point per identity (419; codes = centroid of u of the drawn meshes). {LAB}; part (2) is "
         f"{LAB2}.", "",
         f"Commit of the code that produced the numbers (field `commit` of the json files, `-dirty` if the code was not committed): "
         f"probe and check of the solvers {pj['commit']}, eigenvalues {ej['commit']}; part (2) and GT in their own json files. Job "
         "<job>: FAILED only at the probe step (check of the GT duplicates too strict), the eig step succeeded; "
         "probe redone in the following jobs.", ""]
    P = pd.read_csv(THIS / "ed2_probe.csv")
    L += ["### (1) Linear probe of the domain (5 classes, chance 0.20)", "",
          "Sample: " + ", ".join(f"{ed.DOMAIN[v]} {x['n_mesh']} meshes ({x['n_identita']} identities)"
                                   for v, x in pj["campione"].items()) +
          f"; level `mesh` n = {pj['n']['mesh']}, identity level n = {pj['n']['identita']}. Pipeline: {pj['pipeline']}; "
          f"{pj['cv']}; CI: {pj['ic']}. {pj['scaler'][0].upper() + pj['scaler'][1:]}.", "",
          "The accuracies depend on the fold split and on the hyperparameters (below: mean and [min, max] over "
          f"{N_REP} splits, curve in n): two decimals, no stable point estimate. The robust reading is the "
          "direction of the means: u above the GT (below, line Direction).", "",
          f"| input | level | n = {N_PCA}: mean [min, max] over {N_REP} splits | 95% bootstrap CI (split 0) | "
          + " | ".join(f"n = {n}: mean" for n in N_PCAS) + " | source |",
          "|---|---|---|---|" + "---|" * len(N_PCAS) + "---|"]
    for k, lab in INPUTS.items():
        for lev in ("mesh", "identita"):
            q = P[(P["input"] == k) & (P["livello"] == lev)]
            r = q[q["n_pca"] == N_PCA].iloc[0]
            L.append(f"| {lab} | {lev} | {r['media']:.2f} [{r['min']:.2f}, {r['max']:.2f}] | {r['acc_r0']:.2f} "
                     f"[{r['lo_r0']:.2f}, {r['hi_r0']:.2f}] | "
                     + " | ".join(f"{q[q['n_pca'] == n]['media'].iloc[0]:.2f}" for n in N_PCAS)
                     + f" | {src('ed2_probe.csv', q.index[0])}-{q.index[-1] + 2} |")
    dz = pj["direzione"]
    one = 1.0 / (len(VIEWS) * pj["campione"]["famos"]["n_identita"])
    L += ["", "Direction. The robust reading is the comparison between the MEANS over the splits (the code with the lowest mean "
          "against the GT with the highest mean): "
          + "; ".join(f"{k} {d['u_media_min']:.3f} against {d['gt_media_max']:.3f}" for k, d in dz.items()) + ". The "
          "extremes (the worst split of the two codes against the best of the two GT) are tighter: "
          + "; ".join(f"{k} {d['u_min']:.3f} against {d['gt_max']:.3f} (margin {d['margine_estremi']:+.3f})" for k, d in dz.items())
          + f". Variants with margin between the extremes smaller than one error on a FaMoS identity at the identity level "
          f"(1 / (5 x 15) = {one:.3f}), where the order of the extremes is not informative: "
          + (", ".join(k for k, d in dz.items() if abs(d["margine_estremi"]) < one) or "none") + ". Codes above the GT in the extremes in "
          f"{sum(d['u_sopra_gt'] for d in dz.values())} variants of {len(dz)} (`ed2_probe.json`, `direzione`).", ""]
    E2 = THIS / "ed2_pca_equiv.csv"
    if E2.exists():
        Q = pd.read_csv(E2)
        gt = Q[~Q["input"].str.startswith("u|")]
        f = Q[Q["gesdd_fold_falliti"] > 0]
        L += ["PCA solver: `covariance_eigh` (used) against SVD gesdd (`full`) on the same splits "
              f"(`ed2_pca_equiv.csv`, {len(Q)} combinations, node {', '.join(sorted(set(Q['host'])))}). Equal eigenvalues "
              f"(maximum relative difference {Q['autovalori_scarto_rel_max'].max():.0e}), predictions not always: |difference of "
              f"accuracy| per split up to {Q['dacc_eigh_meno_svd'].abs().max():.3f} (n = 64: "
              f"{Q[Q['n_pca'] == 64]['dacc_eigh_meno_svd'].abs().max():.3f}; n = 128, GT side: "
              f"{gt[gt['n_pca'] == 128]['dacc_eigh_meno_svd'].abs().max():.3f}). Exactness holds for the eigenvalues, not for "
              f"the predictions. gesdd does not converge in {len(f)} combinations ("
              + ", ".join(sorted({f"{r['input']} {r['livello']} split {r['divisione']}" for _, r in f.iterrows()}))
              + "; the failed fold is compared only on the others). The failure depends on the node: an earlier run "
              "(diagnosis, different node) found it in splits 6, 13 and 17 of a GT mesh, the internal review in split 1. "
              "Reproducibility across nodes: the accuracies with covariance_eigh recomputed by `pcaeq` coincide with "
              "`ed2_probe.csv` within 1e-12 (check in the code; probe job <job> on one node, `pcaeq` job <job> "
              "on another).", ""]
    Cm = pd.read_csv(THIS / "ed2_probe_confusion.csv")
    L += [f"OOF confusion matrices, mesh level, n = {N_PCA}, split 0 (rows = true, columns = predicted); the "
          "identity level is in `ed2_probe_confusion.csv`.", ""]
    for k, lab in INPUTS.items():
        q = Cm[(Cm["input"] == k) & (Cm["livello"] == "mesh")]
        L += [f"{lab}:", "", "| true \\ pred | " + " | ".join(ed.DOMAIN[v] for v in VIEWS) + " |",
              "|---|" + "---|" * len(VIEWS)]
        L += [f"| {ed.DOMAIN[r['vero']]} | " + " | ".join(str(r[f'pred_{w}']) for w in VIEWS) + " |" for _, r in q.iterrows()]
        L.append("")
    cg = json.loads((THIS / "ed2_controls_gt.json").read_text())
    L += ["Check of the GT configurations against the saved matrices (difference relative to the maximum): max "
          f"{max(c[k]['max_rel'] for v, c in cg.items() if isinstance(c, dict) for k in ('fr', 'sr')):.1e} "
          "(`ed2_controls_gt.json`).", ""]
    kr = json.loads(KREF.read_text())
    L += ["### (2) Subspace of the synthetic held-out (EXPLORATORY)", "", f"Rule: {kr['regola']}.", "",
          "Blindness to Ava: full only for DGCNN-Open. For Compact and Open the rule was committed (<commit>, "
          "16:26:08) after `trunc.csv` of commit <commit> (16:14:51) already showed the held-out curves on Ava-256 "
          "(m = 4..32). The k_ref v1 was committed in <commit> (16:27:49) before the computation of Ava v1 (job <job>, "
          "started at 16:28:06); Ava v1 was therefore visible before `hval` v2 (job <job>, k_ref v2 committed in "
          "<commit> at 16:55:41, Ava v2 job <job> after): no impact, because k_ref v1 and v2 coincide.", "",
          "| model | held-out (views, identities, domains) | mean rel. validation k=4/8/12/16/24/32 | k_ref |",
          "|---|---|---|---|"]
    for pre, lab in ed.MODELS.items():
        h = kr["held_out"][pre]
        L.append(f"| {lab} | {h['n_viste_usate']} ({h['filtro']}), {h['n_identita']}, {'/'.join(h['domains'])} | "
                 + " / ".join(f"{kr['media_rel_validazione'][pre][str(k)]:.3f}" for k in KS) + f" | {kr['k_ref'][pre]} |")
    k1 = json.loads(KREF_V1.read_text())["k_ref"]
    L += ["", "v1 (held-out of Open and DGCNN-Open with 47 crop views; `ed2_k_ref.json`, <commit>): k_ref "
          + ", ".join(f"{ed.MODELS[p]} {k}" for p, k in k1.items()) + "."]
    for f, title in ((f"ed2_trunc_val{V2}.csv", "Validation domains: IN-SAMPLE with respect to the choice of k_ref (the "
                      "rule uses these same domains)"),
                     (f"ed2_trunc_ava{V2}.csv", "Ava-256: outside the choice of k_ref (blind only for DGCNN-Open, above)")):
        if not (THIS / f).exists():
            continue
        L += ["", f"{title}:", "", "| domain | model | full rho [CI] | rho(k_ref) [CI] | k_ref - full [CI] | source |",
              "|---|---|---|---|---|---|"]
        T = pd.read_csv(THIS / f)
        for v in dict.fromkeys(T["dominio"]):
            for pre, lab in ed.MODELS.items():
                q = T[(T["dominio"] == v) & (T["colonna"] == pre)]
                fu, kk = q[q["k"] == 256].iloc[0], q[q["k"] == kr["k_ref"][pre]]
                r = kk.iloc[0]
                L.append(f"| {ed.DOMAIN[v]} | {lab} | {fu['rho']:.3f} [{fu['lo']:.3f}, {fu['hi']:.3f}] | k={r['k']}: "
                         f"{r['rho']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {r['delta']:+.3f} [{r['delta_lo']:+.3f}, "
                         f"{r['delta_hi']:+.3f}] | {src(f, kk.index[0])} |")
    L += ["", "All the k with CI and paired differences: `ed2_trunc_val_v2.csv`, `ed2_trunc_ava_v2.csv`; v1: "
          "`ed2_trunc_val.csv`, `ed2_trunc_ava.csv`.", ""]
    E = json.loads((THIS / "ed2_eig.json").read_text())["models"]
    L += ["### (3) GNM and FLAME 2023 Open on the canonical FR region (area-weighted)", "",
          f"In the comparison with FR and with the codes `empirica_rigid_robust` is used ({N_EIG} samples from the prior, seed {SEED}, "
          "aligned with `Canon.rigid_robust` as the GT); `completa` (no alignment) and `senza_rigide` (first-order LS rigid "
          "alignment) are context.", "",
          "| model | variant | k | m90 | m95 | m99 | PR | RMS FR prior mm | region of the fit (mm3d.json) m90/m95/m99, PR |",
          "|---|---|---|---|---|---|---|---|---|"]
    order = ("empirica_rigid_robust", "completa", "senza_rigide")
    for r in sorted(E, key=lambda r: (r["modello"], order.index(r["variant"]))):
        L.append(f"| {r['modello']} | {r['variant']} | {r['k_id']} | {r['m90']} | {r['m95']} | {r['m99']} | {r['PR']:.1f} | "
                 f"{r['rms_fr_prior_mm']:.2f} | {r['mm3d_m90']}/{r['mm3d_m95']}/{r['mm3d_m99']}, {r['mm3d_PR']:.1f} |")
    L += ["", "Source: `ed2_eig.json`.", ""]
    md = THIS / "README.md"
    old = md.read_text()
    head = old[:old.index("\n## Note ed2")] if "\n## Note ed2" in old else old.rstrip("\n")
    ed.write(md, head + "\n\n" + "\n".join(L))


def selftest() -> None:
    rng = np.random.default_rng(0)
    M = rng.standard_normal((50, 3))
    W = rng.random(50)
    W /= W.sum()
    Q = rigid_basis(M, W)
    G = np.einsum("v,ivd,jvd->ij", W, Q, Q)
    assert np.allclose(G, np.eye(6)), G
    y = np.repeat(np.array(["a", "b"]), 20)
    g = np.asarray([f"{c}{k // 2}" for c, k in zip(y, range(40))])
    b = boot_bacc(y, y.copy(), g, n_boot=20)
    assert np.allclose(b, 1.0)
    L = levels({"u": np.arange(8.0)[:, None], "zgt": np.repeat(np.arange(4.0), 2)[:, None], "agt": np.zeros((8, 1))},
               np.repeat(np.array(["a", "b"]), 4), np.repeat(np.array(["a|1", "a|2", "b|1", "b|2"]), 2))
    assert np.allclose(L["identita"]["X"]["u"][:, 0], [0.5, 2.5, 4.5, 6.5]) and list(L["identita"]["y"]) == ["a", "a", "b", "b"]
    print("[ed2] selftest ok", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("gt", "probe", "pcaeq", "hval", "hava", "eig", "fig", "report", "selftest"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    selftest()
    {"gt": gt_configs, "probe": lambda: probe(a.workers), "eig": eig, "fig": fig, "report": report, "selftest": lambda: None,
     "hval": lambda: hval(a.workers), "hava": lambda: hava(a.workers), "pcaeq": lambda: pcaeq(a.workers)}[a.stage]()


if __name__ == "__main__":
    main()

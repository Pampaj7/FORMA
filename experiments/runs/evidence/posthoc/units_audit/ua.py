#!/usr/bin/env python3
"""AUDIT OF UNITS AND SIZE (POST HOC, DESCRIPTIVE): anthropometry per domain (1b) and size head on the synthetic
held-out set (1c).

    experiments/run.sh experiments/runs/evidence/posthoc/units_audit/ua.py anthro          (ua.sbatch anthro; READS Ava-256 and FaMoS)
    experiments/run.sh experiments/runs/evidence/posthoc/units_audit/ua.py extra           (ua.sbatch extra; FLAME 2020 descriptive only)
    FORMA_ROOT=$PWD <copy>/experiments/run.sh experiments/runs/evidence/posthoc/units_audit/ua.py embed_dg   (ua.sbatch embed_dg; CPU)
    experiments/run.sh experiments/runs/evidence/posthoc/units_audit/ua.py size            (ua.sbatch size)
    experiments/run.sh experiments/runs/evidence/posthoc/units_audit/ua.py report          (README.md from the CSVs)

``anthro`` (1b). Points of the unified region in the GT-F frame in mm (``cgt.Canon.to_F``: u_d R_d p + t_d, frame of
E12), then robust rigid alignment to mu (``Canon.rigid_robust``): the a_i of the FR GT (``train_fr_sr._factor_chunk``,
``targets.CanonTargets``). Size and distances between landmarks are invariant to rigid motions: they depend only on u_d.
Domains:
  hifi3d, faceverse, facescape  pool of 500 of the view (``cgt.native_points``);
  famos       95 registered neutral meshes (train + test, ``cgt.native_points``), mm;
  ava256      200 evaluation subjects (``ava_gt.load``, u = 1 mm declared, frame of ``ava_gt.main``);
  bfm, ict, gnm  pool of the FR GT (train + held-out: ``CANONICAL_GT/train/fr_train.npz``, the a_i), sample of at
              most N_MAX per domain (seed SEED); bfm = original REMESH meshes already normalized by similarity;
  flame2023, bfm2019  N_MAX identities from the prior of the generator of the stream (``sources.MMSource.identity``,
              seed SEED), frame of ``targets.CanonTargets`` (FLAME 2023 Open: frame ``flame``, m -> mm; BFM 2019:
              ``frame.mm_per_unit`` declared).
Measures per identity: centroid size WEIGHTED cs_w = sqrt(sum_v W_v ||x_v - c_w||^2) (``Canon.centroid_size``, W
normalized area weights: the S of the GT) and NOT weighted cs_u = sqrt(mean_v ||x_v - mean x||^2); iBUG landmarks 36,
39, 42, 45 (right ex, right en, left en, left ex) from the FLAME embedding (``famos_common.flame_lmk68``) carried onto
the region: if the three FLAME vertices of the face of the landmark are all points of the region (``flame_vidx``), the
landmark is the same barycentric combination of the points of the region (exact on FLAME, identical for all domains
through the maps), otherwise the closest point of the region (``cgt.eye_proxies``); exex = |36 - 45|, enen = |39 - 42|.
For comparison, the same widths from the 12 proxies of ``cgt.eye_proxies`` (``ava_gt.widths``: biocular, intercanthal,
ipd). Decomposition of FR (same identities, all pairs i < j): d_FR (``Canon.distances``), |S_i - S_j|, shape term
sqrt(S_i S_j) d_P, ||c_i - c_j|| (exact identity of ``train_fr_sr``).
Literature (LIT, young adults, sex: simple mean of the M and F means): East Asia (hifi3d, faceverse, facescape)
against HK_Han, the others against NAW; flagged if |median / reference - 1| > 15%.

``embed_dg`` (1c, only FORMA-DGCNN-Open): embeddings [s, u] of the monitoring held-out set with the training generators,
CPU, with the FROZEN COPY of the run (as ``open_dgcnn_eval.sbatch``, ``dev_eval.py calib``), saved in
``dg_heldout.npz`` (not included); check: the recomputed c = ``calib_e230.json``.

``extra``: means of FLAME 2020 and FLAME 2023 Open with the same landmark construction (FLAME 2020 only as a descriptive
comparison, never in training) and, for the linear 3DMMs of the stream (facescape, hifi3d, faceverse, gnm, ict, flame2023,
bfm2019), the share of the identity variance along the scale direction of the mean and the implied CV of S.

``size`` (1c). Predicted S = exp(s) (``factorized_v3``: s = log centroid size in mm). Compact s1: held-out embeddings of
``fact_calib`` (100 identities x 5 labels for bfm, ict, gnm), true S = the training table
(``--size_table``, ``factorized_v3.load_log_cs``); Open (embeddings of ``me_calib``) and DGCNN-Open (``embed_dg``): true
S = S of the GT of the held-out set (``heldout.load_heldout``), generators gnm, ict, flame2023. Per domain and set of
views: per mesh e = S_pred - S_true; MdAE = median |e|, bias = median e, MdRE %, median ratio, r per identity
(mean of the views); 95% percentile CI with 1000 bootstrap replicates per identity (seed 1234).
Outputs in this folder: anthro.csv, lit.csv, fr_decomp.csv, size.csv, controls.json, README.md (``report``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = Path(os.environ.get("FORMA_ROOT", THIS.parents[4])).resolve()
LAB = "POST HOC, DESCRIPTIVE"
SEED, N_MAX, N_BOOT, BOOT_SEED = 20261030, 1000, 1000, 1234
EVAL = ("hifi3d", "faceverse", "facescape")
TRAIN = ("bfm", "ict", "gnm")
GEN = ("flame2023", "bfm2019")
ORDER = ("hifi3d", "facescape", "faceverse", "ava256", "famos", "bfm", "ict", "gnm", "flame2023", "bfm2019")
NAMES = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "ava256": "Ava-256", "famos": "FaMoS",
         "bfm": "BFM (normalized REMESH, GT pool train + held-out)", "ict": "ICT (GT pool train + held-out)",
         "gnm": "GNM (GT pool train + held-out)",
         "flame2023": "FLAME 2023 Open (prior)", "bfm2019": "BFM 2019 (prior)"}
LMK = (36, 39, 42, 45)
# means in mm (M, F); exact sources in the README
LIT = {"NAW": {"exex": (91.2, 87.8), "enen": (33.3, 31.8),
               "fonte": "Farkas, Katic & Forrest 2007, Ann Plast Surg 59(6):692-698 (NAW norms, M n=109, F n=200), "
                        "values as reported in Virdi et al. 2019, Maxillofac Plast Reconstr Surg 41:9 "
                        "(PMC6384287), Tab. 2-3"},
       "HK_Han": {"exex": (93.00, 88.39), "enen": (40.61, 38.27),
                  "fonte": "Jayaratne, Deutsch & Zwahlen 2013, Biomed Res Int 2013:821428 (PMC3730197), Tab. 2 "
                           "(3dMDface, Han Chinese of Hong Kong, 51 M + 52 F, 18-35 years)"}}
LIT_OF = {d: ("HK_Han" if d in EVAL else "NAW") for d in ORDER}
FR_JSON = {"hifi3d": REPO / "datasets/CANONICAL_GT/eval/hifi3d_fr.json",
           "faceverse": REPO / "datasets/CANONICAL_GT/eval/faceverse_fr.json",
           "facescape": REPO / "datasets/CANONICAL_GT/eval/facescape_fr.json",
           "ava256": REPO / "datasets/AVA256/gt/ava256_eval_fr.json"}
CS_NPZ = {d: REPO / f"datasets/CANONICAL_GT/eval/{d}_centroid_size.npz" for d in EVAL}
CS_NPZ["ava256"] = REPO / "datasets/AVA256/gt/ava256_eval_centroid_size.npz"
CS_NPZ["famos_test"] = REPO / "datasets/CANONICAL_GT/eval/famos_test_centroid_size.npz"
FAMOS_FR_JSON = REPO / "datasets/CANONICAL_GT/eval/famos_test_fr.json"
TRAIN_DIR = REPO / "datasets/CANONICAL_GT/train"
EV = REPO / "experiments/runs/evidence"
COMPACT = "factorized_s1234"
OPEN_NPZ = REPO / "experiments/runs/massive_eval/calib/open.npz"
OPEN_JSON = EV / "massive_eval/calib/open.json"
DG_RUN = REPO / "experiments/runs/massive_release/release_open_dgcnn_geom"
DG_JSON = DG_RUN / "dev_eval_native/calib_e230.json"
DG_NPZ = THIS / "dg_heldout.npz"
HELDOUT = REPO / "datasets/MASSIVE_HELDOUT"
TOL = 1e-9


def out(name: str) -> Path:
    return THIS / name


def write(path: Path, text: str) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def ctrl_update(**kw) -> None:
    p = out("controls.json")
    c = json.loads(p.read_text()) if p.exists() else {"label": LAB}
    c.update(kw)
    write(p, json.dumps(c, indent=1, default=float) + "\n")


def q(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"n": int(len(x)), "mediana": float(np.median(x)), "q25": float(np.percentile(x, 25)),
            "q75": float(np.percentile(x, 75)), "media": float(x.mean()), "sd": float(x.std(ddof=1)),
            "cv": float(x.std(ddof=1) / x.mean())}


# ----------------------------------------------------------------------------------------------------- 1b

def _paths() -> None:
    for p in (REPO / "v3_work/canonical_gt", REPO / "v3_work/stream", REPO / "experiments/ava256", REPO / "experiments/famos"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def landmark_map(cn) -> dict:
    """iBUG 36, 39, 42, 45 on the region: (indices (4, 3), barycentric (4, 3)) exact where the FLAME face of the landmark
    lies in the region, otherwise the proxy of ``cgt.eye_proxies`` (repeated index, weight 1)."""
    import cgt
    import famos_common as fc
    from domains import FLAME2023_PKL
    from flame_model import load_flame
    f = np.asarray(load_flame(str(FLAME2023_PKL))["f"], np.int64)      # same topology as FLAME 2020
    fi, bc = fc.flame_lmk68()
    pos = {int(v): k for k, v in enumerate(cn.sp.z["flame_vidx"])}
    eyes = cgt.eye_proxies(cn)                                       # 12 proxies: 36-41, 42-47
    prox = {36: eyes["idx"][0], 39: eyes["idx"][3], 42: eyes["idx"][6], 45: eyes["idx"][9]}
    idx, w, kind = [], [], []
    for lm in LMK:
        tri = f[fi[lm]]
        if all(int(v) in pos for v in tri):
            idx.append([pos[int(v)] for v in tri])
            w.append(bc[lm])
            kind.append("esatto")
        else:
            idx.append([prox[lm]] * 3)
            w.append([1.0, 0.0, 0.0])
            kind.append("sostituto")
    return {"idx": np.asarray(idx), "w": np.asarray(w, np.float64), "kind": dict(zip(map(str, LMK), kind)),
            "eyes": eyes}


def measures(cn, X: np.ndarray, lm: dict) -> dict:
    import ava_gt
    L = np.einsum("nkcd,kc->nkd", X[:, lm["idx"]], lm["w"])
    pw = ava_gt.widths(X, lm["eyes"]["idx"])
    Xc = X - X.mean(1, keepdims=True)
    return {"cs_w": cn.centroid_size(X), "cs_u": np.sqrt((Xc ** 2).sum(-1).mean(1)),
            "exex": np.linalg.norm(L[:, 0] - L[:, 3], axis=1), "enen": np.linalg.norm(L[:, 1] - L[:, 2], axis=1),
            "exex_proxy": pw["biocular"], "enen_proxy": pw["intercanthal"], "ipd_proxy": pw["ipd"]}


def fr_decomp(cn, a: np.ndarray) -> dict:
    """Medians over the pairs i < j of d_FR and of its terms (``train_fr_sr``: d_FR^2 = |dc|^2 + dS^2 + S_i S_j d_P^2)."""
    S, c = cn.centroid_size(a), cn.centroid(a)
    z = (a - c[:, None]) / S[:, None, None]
    iu = np.triu_indices(len(a), 1)
    D = cn.distances(a)[iu]
    dP = cn.distances(z)[iu]
    dS = np.abs(S[iu[0]] - S[iu[1]])
    shape = np.sqrt(S[iu[0]] * S[iu[1]]) * dP
    cen = np.linalg.norm(c[iu[0]] - c[iu[1]], axis=1)
    rel = np.abs(np.sqrt(cen ** 2 + dS ** 2 + shape ** 2) / D - 1.0)
    return {"n_coppie": int(len(D)), "fr_med": float(np.median(D)), "dS_med": float(np.median(dS)),
            "forma_med": float(np.median(shape)), "dP_med": float(np.median(dP)), "centroidi_med": float(np.median(cen)),
            "quota_taglia_med": float(np.median(dS ** 2 / D ** 2)), "quota_forma_med": float(np.median(shape ** 2 / D ** 2)),
            "identita_max_rel": float(rel.max())}


def load_domain(d: str, cn, tg, rng) -> tuple[np.ndarray, dict]:
    """(a (n, m, 3) mm, aligned with the robust rigid alignment, info) of the domain ``d``."""
    import cgt
    info = {}
    if d in EVAL + ("famos",):
        nat = cgt.native_points(d, cn)
        a = cn.rigid_robust(cn.to_F(nat["domain"], nat["P"]))["a"]
        info["ids"] = list(nat["ids"])
        if d == "famos":
            info["split"] = nat["split"]
        if d == "facescape":                  # standardized z of the identities (make_eval_gt: core @ (mean + sd z))
            import make_eval_gt as meg
            Z = np.stack([np.load(meg._identity_file(d, s))["weights"] for s in nat["ids"]]).astype(np.float64)
            info["z"] = {"k": int(Z.shape[1]), "sd_tutti": float(Z.std()), "rms_per_identita_med":
                         float(np.median(np.sqrt((Z ** 2).mean(1)))), "media_tutti": float(Z.mean())}
    elif d == "ava256":
        import ava_gt
        data = ava_gt.load()
        ev = [r["view_id"] for r in json.loads((REPO / "datasets/AVA256/gt/ids.json").read_text())["eval"]]
        pos = {c["view_id"]: k for k, c in enumerate(data["caps"]) if data["valid"][k]}
        ii = np.array([pos[v] for v in ev])
        cn.frames["ava256"] = {"u": ava_gt.U_MM, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
        a = cn.rigid_robust(cn.to_F("ava256", data["P"][ii]))["a"]
        info["ids"] = ev
    elif d in TRAIN:
        with np.load(TRAIN_DIR / "fr_train.npz") as z:
            dom = z["domain"].astype(str)
            ii = np.flatnonzero(dom == d)
            n_dom = len(ii)
            ii = np.sort(rng.choice(ii, min(N_MAX, len(ii)), replace=False))
            a = z["a"][ii].astype(np.float64).reshape(len(ii), -1, 3) / np.sqrt(cn.sp.w)[None, :, None]
            names = z["names"][ii]
        with np.load(TRAIN_DIR / "centroid_size_bfm_ict_gnm.npz") as z:
            if not np.array_equal(z["names"][ii], names):
                raise SystemExit("centroid_size_bfm_ict_gnm.npz: names different from fr_train.npz")
            info["S_file"] = z["S"][ii]
        info["n_dominio"] = n_dom
    else:
        src = tg.srcs[d]
        P = np.stack([src.neutral_points(src.identity(rng)) for _ in range(N_MAX)])
        a = cn.rigid_robust(cn.to_F(d, P))["a"]
    return a, info


def anthro() -> None:
    _paths()
    import cgt  # noqa: F401  (frame and space)
    import sources as S
    from targets import CanonTargets
    srcs = S.build_sources(list(GEN), S.Unified())
    tg = CanonTargets(srcs)
    tg.srcs = srcs
    cn = tg.cn
    lm = landmark_map(cn)
    rows, lit, dec, ctrl = [], [], [], {"landmark": lm["kind"],
                                        "sostituti_distanza_su_flame_mm": [float(x) for x in lm["eyes"]["proxy_mm"]]}
    # FLAME 2023 mean: reference of the definition of the landmarks (same construction)
    src = srcs["flame2023"]
    m0 = cn.to_F("flame2023", src.neutral_points(np.zeros(src.id_u.shape[-1]))[None])
    ctrl["flame2023_media"] = {k: float(v[0]) for k, v in measures(cn, m0, lm).items()}
    for d in ORDER:
        rng = np.random.default_rng([SEED, ORDER.index(d)])
        a, info = load_domain(d, cn, tg, rng)
        M = measures(cn, a, lm)
        c = {"n": int(len(a)), "unita": cn.frames.get(d, {}).get("unit_source", "mm (captures)"),
             "u": float(cn.frames[d]["u"]) if d in cn.frames else 1.0}
        if d in CS_NPZ:
            with np.load(CS_NPZ[d]) as z:
                ref = dict(zip([str(s) for s in z["names"]], z["S"]))
            c["cs_vs_gt_max_rel"] = float(max(abs(M["cs_w"][k] / ref[s] - 1.0) for k, s in enumerate(info["ids"])))
        if d == "famos":
            import famos_common as fc
            with np.load(CS_NPZ["famos_test"]) as z:
                ref = dict(zip([str(s) for s in z["names"]], z["S"]))
            te = [k for k in range(len(a)) if info["split"][k] == "test"]
            c["cs_vs_gt_test_max_rel"] = float(max(abs(M["cs_w"][k] / ref[fc.view_id(info["ids"][k])] - 1.0) for k in te))
        if "S_file" in info:
            c["cs_vs_file_max_rel"] = float(np.abs(M["cs_w"] / info["S_file"] - 1.0).max())
            c["n_dominio_pool_gt"] = info["n_dominio"]
        if "z" in info:
            c["facescape_z"] = info["z"]
        for k, v in M.items():
            rows.append({"label": LAB, "dominio": d, "misura": k, **q(v)})
        for k in ("exex", "enen"):
            med = float(np.median(M[k]))
            for ref_name, r in LIT.items():
                v = float(np.mean(r[k]))
                lit.append({"label": LAB, "dominio": d, "misura": k, "mediana_mm": med, "riferimento": ref_name,
                            "primario": ref_name == LIT_OF[d], "valore_lit_mm": v, "scarto_pct": 100 * (med / v - 1),
                            "fuori_15": bool(abs(med / v - 1) > 0.15)})
        if d == "famos":
            te = np.flatnonzero(info["split"] == "test")
            dt = fr_decomp(cn, a[te])
            c["fr_med_test_vs_json"] = dt["fr_med"] - json.loads(FAMOS_FR_JSON.read_text())["median"]
        dd = fr_decomp(cn, a)
        if d in FR_JSON:
            c["fr_med_vs_json"] = dd["fr_med"] - json.loads(FR_JSON[d].read_text())["median"]
        dec.append({"label": LAB, "dominio": d, "n": int(len(a)), **dd,
                    "cs_w_med": float(np.median(M["cs_w"])), "cs_w_sd": float(M["cs_w"].std(ddof=1)),
                    "cs_w_cv": float(M["cs_w"].std(ddof=1) / M["cs_w"].mean())})
        ctrl[d] = c
        print(f"[ua] {d}: n {len(a)}, cs_w {np.median(M['cs_w']):.2f}, exex {np.median(M['exex']):.2f}, enen "
              f"{np.median(M['enen']):.2f}, FR {dd['fr_med']:.2f} {c}", flush=True)
    pd.DataFrame(rows).to_csv(out("anthro.csv"), index=False)
    pd.DataFrame(lit).to_csv(out("lit.csv"), index=False)
    pd.DataFrame(dec).to_csv(out("fr_decomp.csv"), index=False)
    ctrl_update(anthro=ctrl, lit={k: v["fonte"] for k, v in LIT.items()})


def extra() -> None:
    """Means of FLAME 2020 and 2023 with the same construction (FLAME 2020 descriptive only, never training) and, for the
    linear 3DMMs, the share of the identity variance along the scale direction of the mean (weights W, centred basis;
    implied first-order CV of S with z ~ N(0, 1))."""
    _paths()
    import sources as S
    from targets import CanonTargets
    from domains import FLAME2023_PKL
    from flame_model import load_flame, model_path
    doms = ("facescape", "hifi3d", "faceverse", "gnm", "ict", "flame2023", "bfm2019")
    srcs = S.build_sources(list(doms), S.Unified(), release=True)
    cn = CanonTargets(srcs).cn
    lm = landmark_map(cn)
    res = {"flame_medie": {}, "scala_3dmm": {}}
    for name, pkl in (("flame2020", model_path()), ("flame2023", str(FLAME2023_PKL))):
        X = cn.to_F("flame", cn.sp.map("flame", np.asarray(load_flame(pkl)["v_template"], np.float64))[None])
        res["flame_medie"][name] = {k: float(v[0]) for k, v in measures(cn, X, lm).items()}
    W = cn.W
    for d in doms:
        m, B = srcs[d].mean_u, srcs[d].id_u                        # (n, 3), (n, 3, k), native units
        s = m - W @ m
        Bc = B - np.einsum("v,vdk->dk", W, B)[None]
        cs = np.sqrt(W @ (s ** 2).sum(1))
        proj = np.einsum("v,vd,vdk->k", W, s, Bc) / cs             # coordinate along the unit scale direction
        tot = np.einsum("v,vdk->k", W, Bc ** 2).sum()
        res["scala_3dmm"][d] = {"k": int(B.shape[-1]), "quota_varianza_scala": float((proj ** 2).sum() / tot),
                                "cv_S_primo_ordine": float(np.sqrt((proj ** 2).sum()) / cs)}
        print(f"[ua] extra {d}: {res['scala_3dmm'][d]}", flush=True)
    print(f"[ua] extra flame: {res['flame_medie']}", flush=True)
    ctrl_update(extra=res)


# ----------------------------------------------------------------------------------------------------- 1c

def embed_dg() -> None:
    """DGCNN-Open embeddings of the held-out set with the frozen copy (sys.path from the copy: me_calib sets it)."""
    code = (DG_RUN / "code").resolve()
    sys.path.insert(0, str(code / "experiments/massive_eval"))
    import me_calib as mc
    if not Path(mc.__file__).resolve().is_relative_to(code):
        raise SystemExit(f"me_calib from {mc.__file__}, expected the copy {code}")
    import fact_calib as fc
    import sources as S
    cal = json.loads(DG_JSON.read_text())
    ck = Path(cal["checkpoint"]).resolve()
    doms = mc.generators(ck)
    Hd = mc.H.load_heldout(HELDOUT, doms)
    Hd["root"] = HELDOUT
    Z, info = mc.H.embed(ck, Hd, "cpu")
    prim = mc.calib(Z, Hd["rows"], Hd["gt"], fc.dp_of(ck), float(np.sqrt(S.Unified().A)), doms, expr=False)
    dc = abs(prim["c_median"] - cal["c_median"])
    np.savez(DG_NPZ, Z=Z, key=np.asarray([r["key"] for r in Hd["rows"]]), domain=np.asarray([r["domain"] for r in Hd["rows"]]),
             label=np.asarray([r["label"] for r in Hd["rows"]]), expr=np.asarray([r["expr"] for r in Hd["rows"]]),
             checkpoint=str(ck))
    ctrl_update(embed_dg={"codice": str(code), "checkpoint": str(ck), "c_recomputed": prim["c_median"],
                          "c_calib_e230": cal["c_median"], "abs_diff": dc, "n_viste": int(len(Z))})
    print(f"[ua] embed_dg: c {prim['c_median']:.6f} against {cal['c_median']:.6f} ({dc:.1e}), {len(Z)} views", flush=True)
    if dc > 1e-6:
        raise SystemExit("recomputed c different from calib_e230.json")


def boot_stats(Sp: np.ndarray, St: np.ndarray, ids: np.ndarray) -> dict:
    """Per-mesh statistics and per-identity CIs (1000 replicates)."""
    import cgt
    e = Sp - St
    u, inv = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)

    def one(w):
        return np.array([cgt.weighted_median(np.abs(e)[None], w)[0], cgt.weighted_median(e[None], w)[0],
                         cgt.weighted_median((100 * np.abs(e) / St)[None], w)[0],
                         cgt.weighted_median((Sp / St)[None], w)[0]])

    pt = one(np.ones(len(e)))
    B = np.stack([one(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(np.float64))
                  for _ in range(N_BOOT)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    mp = np.bincount(inv, Sp) / np.bincount(inv)
    mt = np.bincount(inv, St) / np.bincount(inv)
    res = {"n_mesh": int(len(e)), "n_id": int(len(u)), "S_vera_med": float(np.median(mt)), "S_vera_sd": float(mt.std(ddof=1)),
           "S_pred_med": float(np.median(mp)), "S_pred_sd": float(mp.std(ddof=1)),
           "bias_media": float(e.mean()), "r_identita": float(np.corrcoef(mp, mt)[0, 1]),
           "pendenza_ols_identita": float(np.polyfit(mt, mp, 1)[0])}
    for k, n in enumerate(("mdae", "bias_med", "mdre_pct", "rapporto_med")):
        res[n], res[n + "_lo"], res[n + "_hi"] = float(pt[k]), float(lo[k]), float(hi[k])
    return res


def size() -> None:
    sys.path[:0] = [str(REPO / "v3_work/trainer/tools"), str(REPO / "experiments/runs/evidence/posthoc/single_fr"),
                    str(REPO / "v3_work/canonical_gt")]
    import fact_calib as fc
    import sf
    import factorized_v3 as fz
    from common import domain_of
    rows, ctrl = [], {}
    # Compact s1: held-out set of fact_calib, true S from the training table
    Z, subj, topo, ck = sf.held(fc.OUT_EMB / COMPACT / "embeddings.npz")
    ref = fc.load()[COMPACT]
    if ck.resolve() != Path(ref["checkpoint"]).resolve():
        raise SystemExit(f"{COMPACT}: embeddings of {ck}")
    import torch
    args = torch.load(ck, map_location="cpu", weights_only=False)["args"]
    args = args if isinstance(args, dict) else vars(args)
    log_cs = fz.load_log_cs(args["size_table"])
    St = np.exp([log_cs[s.lower()] for s in subj])
    Sp = np.exp(Z[:, 0])
    dom = np.asarray([domain_of(s) for s in subj])
    ids = np.asarray(subj)
    ctrl["compact"] = {"checkpoint": str(ck), "size_table": args["size_table"],
                       "size_mask_domains": args.get("size_mask_domains", ""), "scale_aug": args.get("scale_aug", ""),
                       "lambda_size": args.get("lambda_size"), "labels": sorted(set(topo.tolist()))}
    for d in ("bfm", "ict", "gnm"):
        k = dom == d
        rows.append({"label": LAB, "modello": "FORMA-Compact s1", "dominio": d, "viste": "all (5 labels, neutral)",
                     "taglia_supervisionata": d not in args.get("size_mask_domains", "").split(","),
                     **boot_stats(Sp[k], St[k], ids[k])})
    # pool of the GT (train + held-out): size of the normalized BFM meshes against ICT and GNM
    with np.load(TRAIN_DIR / "centroid_size_bfm_ict_gnm.npz") as z:
        Sall, dall = z["S"], z["domain"].astype(str)
    med = {d: float(np.median(Sall[dall == d])) for d in ("bfm", "ict", "gnm")}
    ctrl["taglia_pool_gt"] = {"mediana_mm": med, "n": {d: int((dall == d).sum()) for d in med},
                               "sd_mm": {d: float(Sall[dall == d].std(ddof=1)) for d in med},
                               "bfm_su_ict": med["bfm"] / med["ict"], "bfm_su_gnm": med["bfm"] / med["gnm"]}
    # Open and DGCNN-Open: monitoring held-out set
    sys.path.insert(0, str(REPO / "experiments/massive_eval"))
    import me_calib as mc
    import sources as S
    for name, npz, cj in (("FORMA-Open", OPEN_NPZ, OPEN_JSON), ("FORMA-DGCNN-Open s1", DG_NPZ, DG_JSON)):
        cal = json.loads(cj.read_text())
        with np.load(npz) as z:
            Z, key, dom, lab, ex = z["Z"], z["key"].astype(str), z["domain"].astype(str), z["label"].astype(str), z["expr"].astype(str)
        doms = list(cal["generators"])
        Hd = mc.H.load_heldout(HELDOUT, doms)
        if [r["key"] for r in Hd["rows"]] != key.tolist() or [r["label"] for r in Hd["rows"]] != lab.tolist():
            raise SystemExit(f"{name}: rows of the held-out set different from the embeddings")
        ck = REPO / cal["checkpoint"] if not Path(cal["checkpoint"]).is_absolute() else Path(cal["checkpoint"])
        prim = mc.calib(Z, Hd["rows"], Hd["gt"], fc.dp_of(ck), float(np.sqrt(S.Unified().A)), doms, expr=False)
        ctrl[name] = {"embedding": str(npz), "c_recomputed": prim["c_median"], "c_json": cal["c_median"],
                      "abs_diff": abs(prim["c_median"] - cal["c_median"])}
        if ctrl[name]["abs_diff"] > TOL:
            raise SystemExit(f"{name}: c {prim['c_median']} against {cal['c_median']}")
        St = np.asarray([Hd["gt"][k]["S"] for k in key])
        Sp = np.exp(Z[:, 0])
        for d in doms:
            for vname, keep in (("neutral without crop", (dom == d) & (lab != "crop") & (ex == "neutral")),
                                ("all (expressions and crops included)", dom == d)):
                rows.append({"label": LAB, "modello": name, "dominio": d, "viste": vname, "taglia_supervisionata": True,
                             **boot_stats(Sp[keep], St[keep], key[keep])})
    pd.DataFrame(rows).to_csv(out("size.csv"), index=False)
    ctrl_update(size=ctrl)
    print(pd.DataFrame(rows)[["modello", "dominio", "viste", "n_id", "S_vera_med", "S_pred_med", "mdae", "bias_med",
                              "r_identita"]].to_string(), flush=True)


# --------------------------------------------------------------------------------------------------- report

def report() -> None:
    import subprocess
    A, L, D, Z = (pd.read_csv(out(f"{n}.csv")) for n in ("anthro", "lit", "fr_decomp", "size"))
    C = json.loads(out("controls.json").read_text())
    rel = lambda n: str(out(n).relative_to(REPO))  # noqa: E731
    ln = lambda i: i + 2                             # noqa: E731  (row of the csv: header = 1)
    head = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h", "--", str(THIS / "ua.py")],
                          capture_output=True, text=True).stdout.strip()
    f = lambda x, d=2: f"{x:.{d}f}"                  # noqa: E731
    CJ = out("controls.json").read_text().splitlines()

    def cj(*keys) -> str:
        """``controls.json:<line>`` of the nested key (keys in nesting order)."""
        i = 0
        for k in keys:
            i = next(n for n in range(i, len(CJ)) if CJ[n].lstrip().startswith(f'"{k}":'))
        return f"{rel('controls.json')}:{i + 1}"

    Lx = [f"# Audit of units and size ({LAB})", "",
          f"**{LAB}.** Generated by `ua.py report` (code {head or 'not committed'}); definitions in the docstring of "
          "`ua.py`. No evaluation of methods on Ava-256 or FaMoS: only aggregated statistics of the GT.", "",
          "## 1b. Anthropometry per domain (mm, median [IQR])", "",
          "cs_w = centroid size WEIGHTED by area (the S of the FR GT), cs_u = unweighted; exex = |iBUG 36 - 45|, "
          "enen = |iBUG 39 - 42| from the FLAME landmarks carried onto the unified region (" +
          ", ".join(f"{k}: {v}" for k, v in C["anthro"]["landmark"].items()) + "). In parentheses the same widths "
          "from the proxies of `cgt.eye_proxies` (closest point of the region).", "",
          "| domain | n | unit | cs_w | sd cs_w (CV) | cs_u | exex | enen | exex proxy | enen proxy | rows |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in ORDER:
        g = lambda m: A[(A.dominio == d) & (A.misura == m)]  # noqa: E731
        r = {m: g(m).iloc[0] for m in ("cs_w", "cs_u", "exex", "enen", "exex_proxy", "enen_proxy")}
        iqr = lambda x: f"{f(x.mediana)} [{f(x.q25)}, {f(x.q75)}]"  # noqa: E731
        lines = f"{rel('anthro.csv')}:{ln(g('cs_w').index[0])}-{ln(g('ipd_proxy').index[0])}"
        Lx.append(f"| {NAMES[d]} | {int(r['cs_w'].n)} | {C['anthro'][d]['unita']} (u {C['anthro'][d]['u']:.4g}) | "
                  f"{iqr(r['cs_w'])} | {f(r['cs_w'].sd)} ({100 * r['cs_w'].cv:.1f}%) | {iqr(r['cs_u'])} | {iqr(r['exex'])} | "
                  f"{iqr(r['enen'])} | {f(r['exex_proxy'].mediana)} | {f(r['enen_proxy'].mediana)} | {lines} |")
    fl = C["extra"]["flame_medie"]
    fm = C["anthro"]["flame2023_media"]
    pct = lambda x, k: 100 * (x / np.mean(LIT["NAW"][k]) - 1)  # noqa: E731
    Lx += ["", "Means with the same construction (FLAME 2020 descriptive only): " + "; ".join(
        f"{n} cs_w {f(v['cs_w'])}, exex {f(v['exex'])}, enen {f(v['enen'])} mm ({cj('extra', 'flame_medie', n)})"
        for n, v in fl.items()) + f". Check: FLAME 2023 from the mean of the generator (`anthro`) against the template of the pkl "
        f"(`extra`), max |diff| {max(abs(fm[k] - fl['flame2023'][k]) for k in fm):.1e} mm ({cj('anthro', 'flame2023_media')}).", "",
           "### Comparison with the literature (young adults; reference = simple mean M/F)", ""]
    for k, v in LIT.items():
        Lx.append(f"- **{k}**: exex M {v['exex'][0]} / F {v['exex'][1]}, enen M {v['enen'][0]} / F {v['enen'][1]} mm. "
                  f"Source: {v['fonte']}.")
    Lx += ["", "| domain | measure | median | primary ref. | value | difference % | beyond 15% | difference % against the other | row |",
           "|---|---|---|---|---|---|---|---|---|"]
    for d in ORDER:
        for m in ("exex", "enen"):
            p = L[(L.dominio == d) & (L.misura == m) & L.primario]
            o = L[(L.dominio == d) & (L.misura == m) & ~L.primario].iloc[0]
            r = p.iloc[0]
            Lx.append(f"| {NAMES[d]} | {m} | {f(r.mediana_mm)} | {r.riferimento} | {f(r.valore_lit_mm)} | "
                      f"{r.scarto_pct:+.1f} | {'**YES**' if r.fuori_15 else 'no'} | {o.riferimento} {o.scarto_pct:+.1f} | "
                      f"{rel('lit.csv')}:{ln(p.index[0])} |")
    fuori = L[L.primario & L.fuori_15]
    en = L[(L.misura == "enen") & (L.riferimento == "NAW")]
    ex = L[(L.misura == "exex") & L.primario]
    Lx += ["", "Beyond 15% from the primary reference: " + (", ".join(f"{NAMES[r.dominio]} {r.misura} ({r.scarto_pct:+.1f}%)"
                                                                  for _, r in fuori.iterrows()) or "none") + ".", "",
           "**en-en.** Same construction against NAW: FLAME 2020 mean " + f"{pct(fl['flame2020']['enen'], 'enen'):+.1f}%, "
           f"FLAME 2023 mean {pct(fl['flame2023']['enen'], 'enen'):+.1f}%; across the domains from "
           + " to ".join(f"{q.scarto_pct:+.1f}% ({NAMES[q.dominio]})" for q in (en.loc[en.scarto_pct.idxmin()], en.loc[en.scarto_pct.idxmax()]))
           + ". The en-en depends on where the inner canthus of the FLAME embedding falls in each template / domain (through "
           "the maps of the unified region): it is not a reliable check of the unit.", "",
           f"**ex-ex (the check of the unit).** Against NAW: FLAME 2020 {pct(fl['flame2020']['exex'], 'exex'):+.1f}%, FLAME 2023 "
           f"{pct(fl['flame2023']['exex'], 'exex'):+.1f}%. Domains beyond 15% on ex-ex (primary reference): "
           f"{', '.join(NAMES[d] for d in ex[ex.fuori_15].dominio) or 'none'} (largest absolute difference "
           f"{ex.loc[ex.scarto_pct.abs().idxmax(), 'scarto_pct']:+.1f}%, {NAMES[ex.loc[ex.scarto_pct.abs().idxmax(), 'dominio']]}); "
           "it is an "
           "INDEPENDENT check of the unit only for FaceScape, Ava-256, FaMoS and the synthetic domains (BFM REMESH, ICT, GNM, FLAME 2023, "
           "BFM 2019). HIFI3D and FaceVerse have u fixed from 63 mm / IPD of the mean of the domain (`frames.json` of E12): their "
           "eye widths follow from the normalization.", "",
           "## 1b. Decomposition of FR per domain (medians over the pairs i < j, mm)", "",
           "d_FR^2 = |dc|^2 + dS^2 + S_i S_j d_P^2 (exact identity, max relative error in `identita_max_rel`). FaMoS: "
           "row on the 95 neutral meshes (train + test); the check against the json is on the 15 test ones (the GT, median "
           f"{json.loads(FAMOS_FR_JSON.read_text())['median']:.2f} mm, `{FAMOS_FR_JSON.relative_to(REPO)}` key `median`). "
           f"Check column: rows `fr_med_vs_json` / `fr_med_test_vs_json` of `{rel('controls.json')}` (anthro.<domain>).", "",
           "| domain | n | median FR | check vs json | sd S | CV S | median |dS| | median shape sqrt(S_i S_j) d_P | median d_P | size share (med) | row |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in D.iterrows():
        cv = C["anthro"][r.dominio].get("fr_med_vs_json", C["anthro"][r.dominio].get("fr_med_test_vs_json"))
        Lx.append(f"| {NAMES[r.dominio]} | {r.n} | {f(r.fr_med)} | {'n/a' if cv is None else f'{cv:.1e}'} | {f(r.cs_w_sd)} | "
                  f"{100 * r.cs_w_cv:.1f}% | {f(r.dS_med)} | {f(r.forma_med)} | {r.dP_med:.4f} | {r.quota_taglia_med:.3f} | "
                  f"{rel('fr_decomp.csv')}:{ln(i)} |")
    fs = D.set_index("dominio")
    Lx += ["", "FaceScape against the other development / Ava domains (ratios of the medians): " + "; ".join(
        f"{NAMES[o]}: cs_w {fs.loc['facescape', 'cs_w_med'] / fs.loc[o, 'cs_w_med']:.3f}, sd S "
        f"{fs.loc['facescape', 'cs_w_sd'] / fs.loc[o, 'cs_w_sd']:.2f}, shape term "
        f"{fs.loc['facescape', 'forma_med'] / fs.loc[o, 'forma_med']:.2f}, d_P {fs.loc['facescape', 'dP_med'] / fs.loc[o, 'dP_med']:.2f}"
        for o in ("hifi3d", "faceverse", "ava256", "famos")) + f" (`{rel('fr_decomp.csv')}`).",
           f"Standardized z of the 500 FaceScape identities: {json.dumps(C['anthro']['facescape'].get('facescape_z'))} "
           f"({cj('anthro', 'facescape', 'facescape_z')}).", "",
           "Scale direction in the linear 3DMMs (`extra`: share of the identity variance along the scale of the mean, implied "
           "first-order CV of S with z ~ N(0, 1)): " + "; ".join(
               f"{d} share {v['quota_varianza_scala']:.4f}, CV {100 * v['cv_S_primo_ordine']:.2f}% ({cj('extra', 'scala_3dmm', d)})"
               for d, v in C["extra"]["scala_3dmm"].items()) + ". Original FaceScape data (the 847 TU scans): "
           "not in the repository (only the bilinear model), so the sd of S on the original data "
           "is not available.", "",
           "## 1c. Size head on the synthetic held-out set (S_pred = exp(s) against true S, mm)", "",
           "Per mesh; 95% bootstrap CI per identity. Compact s1: `size_mask_domains` = "
           f"`{C['size']['compact']['size_mask_domains']}` (BFM OUTSIDE the size loss), scale_aug "
           f"`{C['size']['compact']['scale_aug']}`.", "",
           "| model | domain | views | n id (meshes) | true S median (sd) | pred S median (sd) | MdAE [CI] | median bias [CI] | MdRE % | ratio | r per identity | slope | row |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in Z.iterrows():
        Lx.append(f"| {r.modello} | {r.dominio}{'' if r.taglia_supervisionata else ' (not supervised)'} | {r.viste} | "
                  f"{r.n_id} ({r.n_mesh}) | {f(r.S_vera_med)} ({f(r.S_vera_sd)}) | {f(r.S_pred_med)} ({f(r.S_pred_sd)}) | "
                  f"{f(r.mdae)} [{f(r.mdae_lo)}, {f(r.mdae_hi)}] | {r.bias_med:+.2f} [{r.bias_med_lo:+.2f}, {r.bias_med_hi:+.2f}] | "
                  f"{f(r.mdre_pct)} | {r.rapporto_med:.3f} | {f(r.r_identita, 3)} | {f(r.pendenza_ols_identita, 3)} | "
                  f"{rel('size.csv')}:{ln(i)} |")
    t = C["size"]["taglia_pool_gt"]
    Lx += ["", f"Size of the GT pool (train + held-out, all the identities of `centroid_size_bfm_ict_gnm.npz`): medians "
               + ", ".join(f"{d} {f(v)} mm (sd {f(t['sd_mm'][d])}, n {t['n'][d]})" for d, v in t["mediana_mm"].items())
               + f"; BFM/ICT {t['bfm_su_ict']:.3f}, BFM/GNM {t['bfm_su_gnm']:.3f} ({cj('size', 'taglia_pool_gt')}).", "",
           f"Checks (`{rel('controls.json')}`): centroid size against the GT files (anthro.<domain>.cs_vs_*), FR medians "
           f"against the json files (anthro.<domain>.fr_med_*), recomputed c of Open and DGCNN-Open ({cj('size', 'FORMA-Open', 'abs_diff')}, "
           f"{cj('size', 'FORMA-DGCNN-Open s1', 'abs_diff')}; DGCNN embeddings {cj('embed_dg', 'abs_diff')}).", ""]
    write(out("README.md"), "\n".join(Lx) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("anthro", "extra", "embed_dg", "size", "report"))
    a = p.parse_args()
    {"anthro": anthro, "extra": extra, "embed_dg": embed_dg, "size": size, "report": report}[a.stage]()


if __name__ == "__main__":
    main()

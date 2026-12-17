#!/usr/bin/env python3
"""Control "Single FR embedding" (ctrlfr s1234 / s2345, a single 256-dim embedding trained on FR, with no
size head; POST HOC, DESCRIPTIVE): Ava-256 cell of supp:tab:full_fr and mm agreement (supp:tab:mm).

    experiments/run.sh experiments/runs/evidence/posthoc/single_fr/sf.py calib                          (sf.sbatch calib; SYNTHETIC GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/single_fr/sf.py eval --workers 16 (sf.sbatch eval; READS THE GT, Ava too)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/single_fr/sf.py report           (.tex rows from the CSVs)

``calib``: c = median(FR, mm) / median(||z_i - z_j||) on the synthetic held-out set of the FORMA-Compact c (embeddings from
``sf_embed.py --set heldout``), with the pairs of ``fact_calib.calib_one`` (same domain, different subjects and labels:
297.000 out of 1.500 meshes). FR in mm = ``c3f/gt_frcal.npz`` (the GT ctrlfr is trained on) x ``mm_per_unit_by_domain``
of the json next to it (same-domain pairs). No c existed for ctrlfr (``factorized_calibration.csv``,
``factorized/calib_heldout``). Checks before writing: the same pair selection reproduces c, pairs and medians
of factorized_s1234 in ``factorized_calibration.csv`` (from the existing held-out embeddings, d_P with the SR GT, as
calib_one); the ``sf_embed.py`` chain redone for factorized_s1234 against ``factorized/calib_heldout`` and against the
frozen Ava-256 embeddings (max |dZ|). Output ``calib.json``.

``eval``: rows, masks, seeds and 1.000 replicas of ``experiments/mm_agreement/ma.py`` (``ma.load``: nocrop of the matrix,
FaMoS scan gallery -> scan, Ava-256 398.000 nocrop rows of the frozen run, seed 20261011), no competitor distance
recomputed. ctrlfr columns: development and FaMoS = ``ctrlfr_s<seed>|z`` of ``fact_paired`` (the column of
``full_matrix``), Ava-256 = ``fact_paired.distances`` on the embeddings of ``sf_embed.py --set ava``. Spearman FR (nocrop,
``fm_eval.replicas``) and agreement d = c ||z_i - z_j|| against FR in mm (``ma.Pair`` / ``ma.boot`` / ``ma.records``: MdAE,
MdRE, bias, CCC, ...; 95% percentile CI). Checks: ``ma.repro`` (the paper's FORMA against the sources); ctrlfr on development
and FaMoS against ``full_matrix/spearman.csv`` (common step); factorized_s1234 d_F cal. against
``posthoc/mm_agreement/agreement.csv`` (all statistics, relative tolerance 1e-8 as ``dg_ma.same_as_paper``);
factorized_s1234 with the checkpoint recomputed by ``sf_embed.py`` against the frozen one (Spearman on Ava-256); checkpoint
of the ctrlfr development embeddings = the one of ``sf_embed.py``. Outputs ``spearman.csv``, ``agreement.csv``,
``controls.json``. No writes outside this folder.

``report``: ``rows_full_fr.tex`` (supp:tab:full_fr, full row per seed) and ``rows_mm.tex`` (supp:tab:mm, layout of
``point_variants/dgcnn/open_tex.py``: Domain & Model & MdAE [CI] & MdRE & bias & CCC [CI]), with the csv:row sources in
a comment (row 1 = header).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
EV = REPO / "experiments/runs/evidence"
C3F = EV / "trainer_v3/ablations/c3f"
EMB = THIS / "embed"
CTRL = {"ctrlfr_s1234": "Single FR embedding (control), seed 1", "ctrlfr_s2345": "Single FR embedding (control), seed 2"}
CHECK = "factorized_s1234"
TOL_REL = 1e-8
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")
DOMS = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral",
        "famos": "FaMoS", "ava256": "Ava-256"}
DEV_FORM = {"hifi3d": "hifi", "facescape": "devfs", "faceverse": "fv"}      # fact_paired.FORM_DIR


# ------------------------------------------------------------------------------------------------ calib

def held(npz: Path) -> tuple:
    with np.load(npz, allow_pickle=True) as z:
        return (np.asarray(z["Z"], np.float64), [str(s) for s in z["subjects"]],
                np.asarray([str(t) for t in z["topologies"]]), Path(str(z["checkpoint"])))


def pairs(subj: list, topo: np.ndarray, gpos: dict, domain_of) -> tuple:
    """Pairs of ``fact_calib.calib_one``: i < j, same domain, different subjects, different labels."""
    dom = np.asarray([domain_of(s) for s in subj])
    g = np.asarray([gpos[s] for s in subj])
    i, j = np.triu_indices(len(subj), 1)
    keep = (dom[i] == dom[j]) & (g[i] != g[j]) & (topo[i] != topo[j])
    return i[keep], j[keep], dom, g


def ratio(t: np.ndarray, m: np.ndarray, dom: np.ndarray) -> dict:
    out = {"n_pairs": int(len(t)), "median_fr_mm": float(np.median(t)), "median_model": float(np.median(m)),
           "c_median": float(np.median(t) / np.median(m)), "c_ls": float((t * m).sum() / (m * m).sum())}
    for d in ("bfm", "ict", "gnm"):
        out[f"c_median_{d}"] = float(np.median(t[dom == d]) / np.median(m[dom == d]))
    return out


def calib() -> None:
    sys.path.insert(0, str(REPO / "v3_work/trainer/tools"))
    import fact_calib as fc
    from common import domain_of                    # v3_work/trainer/common.py (fact_calib puts it on the path)
    sys.path.insert(0, str(THIS))
    import sf_embed as se
    import conf_common as cc
    ctrl = {}
    # 1. the pair selection reproduces factorized_s1234 of factorized_calibration.csv (d_P, SR GT)
    G, gpos, dpu_gt = fc.gt_sr()
    ref = fc.load()[CHECK]
    Z, subj, topo, ck = held(fc.OUT_EMB / CHECK / "embeddings.npz")
    i, j, dom, g = pairs(subj, topo, gpos, domain_of)
    r = ratio(G[g[i], g[j]].astype(np.float64) * dpu_gt,
              np.linalg.norm(Z[i, 1:] - Z[j, 1:], axis=1) * ref["dp_per_unit"], dom[i])
    ctrl["regola_su_factorized_s1234"] = {"qui": r, "csv": ref, "scarto_c": abs(r["c_median"] - ref["c_median"])}
    if r["n_pairs"] != ref["n_pairs"] or abs(r["c_median"] - ref["c_median"]) > 1e-12 or \
            abs(r["median_model"] - ref["median_dP_model"]) > 1e-12:
        raise SystemExit(f"calib_one rule not reproduced:{ctrl['regola_su_factorized_s1234']}")
    keys0 = sorted(zip(subj, topo))
    del G
    # 2. sf_embed.py chain: factorized_s1234 redone against the existing held-out embeddings and the frozen Ava ones
    Zn, sn, tn, ckn = held(EMB / "heldout" / CHECK / "embeddings.npz")
    pos = {k: r_ for r_, k in enumerate(zip(sn, tn))}
    if sorted(pos) != keys0 or ckn.resolve() != ck.resolve():
        raise SystemExit("sf_embed held-out differs from factorized/calib_heldout")
    ctrl["catena_heldout_max_abs_dZ"] = float(np.abs(Zn[[pos[k] for k in zip(subj, topo)]] - Z).max())
    spec = cc.load(se.SPEC)
    Zf, sf_, tf_, _ = held(cc.rp(spec["columns"]["models"][CHECK]["embeddings"]))
    Zn, sn, tn, _ = held(EMB / "ava" / CHECK / "embeddings.npz")
    pos = {k: r_ for r_, k in enumerate(zip(sn, tn))}
    ctrl["catena_ava_max_abs_dZ"] = float(np.abs(Zn[[pos[k] for k in zip(sf_, tf_)]] - Zf).max())
    ctrl["catena_ava_max_abs_Z_congelati"] = float(np.abs(Zf).max())
    # 3. c of ctrlfr: FR in mm = gt_frcal x mm_per_unit of the domain
    side = json.loads((C3F / "gt_frcal.json").read_text())
    raw = json.loads((REPO / "datasets/CANONICAL_GT/train/gt_fr_bfm_ict_gnm.json").read_text())
    mpu = side["mm_per_unit_by_domain"]
    # mm_per_unit_d x f_d = mm per unit of the raw FR GT (train_fr_sr.py): same unit as the evaluation GT
    ctrl["mm_per_unit_controllo"] = {d: mpu[d] * side["factor"][d] / raw["mm_per_unit"] - 1 for d in mpu}
    if side["units"] != "mm" or max(abs(x) for x in ctrl["mm_per_unit_controllo"].values()) > 1e-9:
        raise SystemExit(f"gt_frcal: units {side['units']}, check {ctrl['mm_per_unit_controllo']}")
    with np.load(C3F / "gt_frcal.npz", allow_pickle=True) as z:
        F = np.asarray(z["D_orig"], np.float32)
        fpos = {str(n): k for k, n in enumerate(z["names"])}
    out = {"definition": "c = median(FR mm) / median(||z_i - z_j||), pairs of fact_calib.calib_one on the synthetic "
                          "held-out set (same domain, different subjects and labels); FR mm = c3f/gt_frcal.npz D_orig x "
                          "mm_per_unit_by_domain; c_ls = least squares without intercept (sensitivity)",
           "gt": str(C3F / "gt_frcal.npz"), "gt_sha256": cc.sha256(C3F / "gt_frcal.npz"), "controlli": ctrl}
    for p in CTRL:
        e = json.loads((EMB / "heldout" / p / "embed.json").read_text())
        Z, subj, topo, ck = held(Path(e["npz"]))
        if ck.resolve() != se.checkpoint(p, spec).resolve() or sorted(zip(subj, topo)) != keys0:
            raise SystemExit(f"{p}: checkpoint {ck} or held-out meshes differ")
        i, j, dom, g = pairs(subj, topo, fpos, domain_of)
        t = F[g[i], g[j]].astype(np.float64) * np.asarray([mpu[d] for d in dom[i]])
        r = ratio(t, np.linalg.norm(Z[i] - Z[j], axis=1), dom[i])
        out[p] = {**r, "checkpoint": str(ck), "checkpoint_sha256": e["checkpoint_sha256"], "embeddings": e["npz"],
                  "embeddings_sha256": cc.sha256(Path(e["npz"])), "gpu": e["gpu"]}
        print(f"[sf] {p}: c {r['c_median']:.6f} (LS {r['c_ls']:.6f}; bfm {r['c_median_bfm']:.4f} ict "
              f"{r['c_median_ict']:.4f} gnm {r['c_median_gnm']:.4f}), {r['n_pairs']} pairs", flush=True)
    out["stamp"] = cc.stamp()
    (THIS / "calib.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[sf] checks {json.dumps(ctrl)}", flush=True)


# ------------------------------------------------------------------------------------------------- eval

def add_ava(X: dict, fp) -> dict:
    """ctrlfr columns on Ava-256 from the sf_embed.py embeddings, and factorized_s1234 with the recomputed checkpoint."""
    import conf_eval as ce                          # experiments/ava256 put on the path by ma.ava_view
    idx, ctrl = SimpleNamespace(keys=X["keys"]), {}
    for p in [*CTRL, CHECK]:
        e = json.loads((EMB / "ava" / p / "embed.json").read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), idx)
        if ck.resolve() != Path(e["checkpoint"]).resolve() or not np.isfinite(Z).all():
            raise SystemExit(f"{p}: checkpoint {ck} or non-finite embeddings")
        if p == CHECK:
            c = X["ctrl"][f"{CHECK}|c"]
            X["cols"][f"{CHECK}_sf|form_cal"] = fp.distances(Z, X["ia"], X["ib"], ck, (c, c))["form_cal"]
        else:
            X["cols"][f"{p}|z"] = fp.distances(Z, X["ia"], X["ib"], ck)["z"]
        ctrl[p] = {"embeddings": e["npz"], "checkpoint": str(ck), "gpu": e["gpu"], "mesh": int(len(Z))}
    return ctrl


def dev_checkpoints(fp, se, spec) -> dict:
    """Checkpoint of the ctrlfr development embeddings (``fact_paired.embeddings``) = the one of sf_embed.py."""
    out = {}
    for p in CTRL:
        v = "ctrlfr" + ("" if p.endswith("1234") else "s2345")
        for view, dom in DEV_FORM.items():
            with np.load(fp.embeddings(dom, v, "072"), allow_pickle=True) as z:
                ck = Path(str(z["checkpoint"]))
            if ck.resolve() != se.checkpoint(p, spec).resolve():
                raise SystemExit(f"{p} {view}: development embeddings with checkpoint {ck}")
            out[f"{p}|{view}"] = str(ck)
    return out


def evaluate(workers: int) -> None:
    import pandas as pd
    sys.path.insert(0, str(REPO / "experiments/mm_agreement"))
    sys.path.insert(0, str(REPO / "experiments/cross_discretization"))
    sys.path.insert(0, str(THIS))
    import ma
    import cd_eval as cd
    import sf_embed as se
    import conf_common as cc
    cal = {p: json.loads((THIS / "calib.json").read_text())[p]["c_median"] for p in CTRL}
    cd.COLS.extend(c for c in (f"{p}|z" for p in CTRL) if c not in cd.COLS)     # ctrlfr columns of fact_paired
    ns = ma.setup()
    fm, fp = ns["fm"], ns["fp"]
    spec = cc.load(se.SPEC)
    ctrl = {"stamp": ma.stamp(), "c": cal, "dev_checkpoint": dev_checkpoints(fp, se, spec)}
    src_fm = pd.read_csv(ma.SRC["fm"], dtype={"perturbazione": str})
    src_fm = src_fm[(src_fm["passo"] == "common") & (src_fm["gt"] == "fr") & (src_fm["insieme_righe"] == "nocrop")]
    paper = pd.read_csv(ma.OUT / "agreement.csv")
    S, A = [], []
    for v in VIEWS:
        X = ma.load(v, ns)
        cv = {"n_righe_nocrop": int(len(X["rows"])), "seme": X["seed"], "n_soggetti": X["n_subj"]}
        if v == "ava256":
            cv["ava"] = add_ava(X, fp)
        rows, cnt = X["rows"], X["counts"]
        a, b, y = X["sa"][rows], X["sb"][rows], X["gt"][rows]
        for p in CTRL:
            if not np.isfinite(X["cols"][f"{p}|z"][rows]).all():
                raise SystemExit(f"{v} {p}: non-finite distances on the nocrop rows")
        # Spearman FR, nocrop
        cols = {f"{p}|z": X["cols"][f"{p}|z"] for p in CTRL}
        if v == "ava256":
            cols.update({c: X["cols"][c] for c in (f"{CHECK}|form_cal", f"{CHECK}_sf|form_cal")})
        V = fm.replicas(cols, {"fr": X["gt"], "sr": X["gt"]}, X["sa"], X["sb"], cnt, {("nocrop", "-"): rows},
                        list(cols), workers)
        for mi, c in enumerate(cols):
            x = V[:, 0, 0, mi]
            lo, hi = fm.ci(x)
            r = {"dominio": v, "colonna": c, "gt": "fr", "insieme_righe": "nocrop", "rho": float(x[0]),
                 "ic_lo": float(lo), "ic_hi": float(hi), "n_righe": int(len(rows)), "seme": X["seed"],
                 "fonte_rho": np.nan, "fonte_ic_lo": np.nan, "fonte_ic_hi": np.nan, "fonte_max_abs": np.nan}
            q = src_fm[(src_fm["dominio"] == v) & (src_fm["colonna"] == c)]
            if v != "ava256":
                if len(q) != 1:
                    raise SystemExit(f"{v} {c}: {len(q)} rows in full_matrix/spearman.csv")
                q = q.iloc[0]
                r.update(fonte_rho=float(q["rho"]), fonte_ic_lo=float(q["ic_lo"]), fonte_ic_hi=float(q["ic_hi"]),
                         fonte_max_abs=float(max(abs(r["rho"] - q["rho"]), abs(lo - q["ic_lo"]), abs(hi - q["ic_hi"]))))
            S.append(r)
        cv["reproduction_forma"] = ma.repro(v, X, fm, workers)
        # agreement in mm: d = c ||z_i - z_j|| against FR
        base = {"dominio": v, "seme": X["seed"], "n_soggetti": X["n_subj"], "righe": "nocrop", "n_righe": int(len(rows))}
        for p, lab in CTRL.items():
            Vb = ma.boot(ma.Pair(cal[p] * X["cols"][f"{p}|z"][rows], y), a, b, cnt)
            A += ma.records(Vb, {**base, "colonna": f"{p}|z_cal", "metodo": lab, "c": cal[p]})
        # check: factorized_s1234 d_F cal. against posthoc/mm_agreement (same rows, replicas and statistics)
        Vb = ma.boot(ma.Pair(X["cols"][f"{CHECK}|form_cal"][rows], y), a, b, cnt)
        T = pd.DataFrame(ma.records(Vb, {"colonna": f"{CHECK}|form_cal"}))
        P = paper[(paper["dominio"] == v) & (paper["colonna"] == f"{CHECK}|form_cal") & (paper["righe"] == "nocrop")]
        M = P.merge(T, on="stat", suffixes=("", "_qui"), validate="one_to_one")
        d = np.abs(M[["valore", "lo", "hi"]].to_numpy() - M[["valore_qui", "lo_qui", "hi_qui"]].to_numpy())
        cv["accordo_forma_vs_mm_agreement"] = {"stat": int(len(M)), "max_abs": float(d.max()),
                                               "max_rel": float((d / np.fmax(1.0, np.abs(M[["valore", "lo", "hi"]]
                                                                                         .to_numpy()))).max())}
        ctrl[v] = cv
        print(f"[sf] {v}: rows {len(rows)},{json.dumps(cv, default=str)}", flush=True)
        del X
    # checks before writing
    S = pd.DataFrame(S)
    bad = [f"{v}|{m}" for v in VIEWS for m, x in ctrl[v]["reproduction_forma"].items()
           if not (isinstance(x, dict) and x["max_abs"] <= 1e-12)]
    bad += [f"{v}|accordo" for v in VIEWS if not (ctrl[v]["accordo_forma_vs_mm_agreement"]["stat"] == len(ma.STATS) and
                                                  ctrl[v]["accordo_forma_vs_mm_agreement"]["max_rel"] <= TOL_REL)]
    bad += [f"{r.dominio}|{r.colonna}" for r in S.itertuples() if r.dominio != "ava256" and not r.fonte_max_abs <= 1e-12]
    ctrl["problemi"] = bad
    (THIS / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    if bad:
        raise SystemExit(f"[sf] checks failed {bad}: only controls.json written")
    S.to_csv(THIS / "spearman.csv", index=False)
    pd.DataFrame(A).to_csv(THIS / "agreement.csv", index=False)


# ----------------------------------------------------------------------------------------------- report

def num(x: float, f: str) -> str:
    return (f % x).replace("-", "$-$")


def report() -> None:
    import pandas as pd
    S, A = pd.read_csv(THIS / "spearman.csv"), pd.read_csv(THIS / "agreement.csv")
    rel = lambda n: f"experiments/runs/evidence/posthoc/single_fr/{n}"     # noqa: E731
    fr = ["% Generated by experiments/runs/evidence/posthoc/single_fr/sf.py report (POST HOC, DESCRIPTIVE). supp:tab:full_fr, "
          "columns HIFI3D & FaceScape & FaceVerse & FV neutral & FaMoS & Ava-256; Spearman FR, nocrop, 95% CI; "
          "Ava-256 descriptive (398.000 pairs, 1.000 replicas, seed 20261011)."]
    mm = ["% Generated by experiments/runs/evidence/posthoc/single_fr/sf.py report (POST HOC, DESCRIPTIVE). supp:tab:mm, "
          "columns Domain & Model & MdAE (mm) & MdRE (%) & Bias (mm) & CCC; d = c ||z_i - z_j||, c from calib.json "
          "(synthetic held-out, median FR / median d); no size head."]
    for p, lab in CTRL.items():
        cells, refs = [], []
        for v in VIEWS:
            k = S.index[(S["dominio"] == v) & (S["colonna"] == f"{p}|z")]
            r = S.loc[k[0]]
            cells.append(f"\\ci{{{num(r['rho'], '%.3f')}}}{{{num(r['ic_lo'], '%.3f')}}}{{{num(r['ic_hi'], '%.3f')}}}")
            refs.append(f"{DOMS[v]} {rel('spearman.csv')}:{k[0] + 2}")
        fr += [f"% {lab}: " + "; ".join(refs), f"{lab} & " + " & ".join(cells) + " \\\\"]
        for v in VIEWS:
            T = A[(A["dominio"] == v) & (A["colonna"] == f"{p}|z_cal")]
            q = {s: (r, i + 2) for i, r in T.iterrows() for s in [r["stat"]]}
            ci = lambda s, f: f"\\ci{{{num(q[s][0]['valore'], f)}}}{{{num(q[s][0]['lo'], f)}}}{{{num(q[s][0]['hi'], f)}}}"  # noqa: E731
            mm += [f"% {DOMS[v]}, {lab}: c {q['mdae'][0]['c']:.6f}; bias {ci('bias_med', '%.2f')}; MdRE "
                   f"{ci('mdre_pct', '%.1f')}; rows {rel('agreement.csv')}:" +
                   ",".join(str(q[s][1]) for s in ("mdae", "mdre_pct", "bias_med", "ccc")),
                   f"{DOMS[v]} & {lab} & {ci('mdae', '%.2f')} & {num(q['mdre_pct'][0]['valore'], '%.1f')} & "
                   f"{num(q['bias_med'][0]['valore'], '%.2f')} & {ci('ccc', '%.3f')} \\\\"]
    (THIS / "rows_full_fr.tex").write_text("\n".join(fr) + "\n")
    (THIS / "rows_mm.tex").write_text("\n".join(mm) + "\n")
    print("\n".join(fr + mm))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("calib", "eval", "report"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "calib":
        calib()
    elif a.stage == "eval":
        evaluate(a.workers)
    else:
        report()


if __name__ == "__main__":
    main()

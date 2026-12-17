#!/usr/bin/env python3
"""Share of size in the FR GT per domain: why the results change from one generator to another (GT only).

    v3_work/unified_gt/run.sh experiments/size_share/size_share.py          (size_share.sbatch; READS THE test GT)

Domains: HIFI3D, FaceScape (dev), FaceVerse with expressions, FaceVerse neutral (same keys and GT as FaceVerse: the
numbers of the GT coincide, only the rho of the methods change), FaMoS TEST (15 subjects, descriptive). No Ava-256.

Pairs: the pairs of different identities of the unified matrix, at identity level (every pair of subjects once).
Subjects as ``fm_eval.run_view``: for the synthetic views the sorted union of the subjects of the rows of
``fm_eval.rows_view`` (rows and GT of ``fact_paired.rows_for`` / ``bp_paired_e2.all_cross_rows``), all i < j;
FaMoS: the 15 ``view_id`` of ``gt_matrix.npz``, the 105 pairs of ``fact_paired.famos_frame``. GT in physical units:
FR (mm) and SR (d_P, pre-shapes at centroid size 1) of ``CANONICAL_GT/eval`` times the unit of the json, S = centroid size of
FR (``fact_paired.oracle_S``). Check: the GT of the rows of the matrix = these normalized GTs (maximum difference).

Quantities (every replicate weights the pair c_i c_j, as ``fm_eval._rep``):
  - Kendall: FR^2 ~ (S_i - S_j)^2 + S_i S_j d_SR^2; relative error |approximation - FR^2| / FR^2 (median, max;
    on the point only). The rest is the centroid term of the robust rigid alignment (``train_fr_sr`` docstring);
  - share of size = sum w (S_i - S_j)^2 / sum w FR^2, and the share of shape = sum w S_i S_j d_SR^2 / sum w FR^2;
  - Spearman of FR with the size term alone (S_i - S_j)^2 and with the shape term alone S_i S_j d_SR^2 (ranks of the
    repeated rows, Pearson: ``fact_paired._pearson``);
  - CV of S across the identities (std / mean, ddof 0 as ``bp_paired_e2.gt_controls``; weights c_i);
  - SR: median and IQR over the pairs.
Replicates: 1000 per subject, those of the matrix: ``default_rng(seed)`` on the sorted subjects, seed of the T1 of the
domain (HIFI3D 990708, FaceScape 796786, FaceVerse and neutral 271049, read from ``full_matrix/spearman.csv`` and
checked); FaMoS ``famos_eval.bootstrap_counts(15, 1000, 1234)``. Replicate 0 = point; 95% percentile CI.

Link to the results (FR, without crop, read from the CSVs with file:line): oracle size, ICP mm, ICP cs, d_F
uncal. and cal. (s1234, s2345) from ``full_matrix/spearman.csv`` (step ``common``); NoW original and metrical from
``protocols/spearman.csv`` (the plug-ins of ``competitors_new``, with the exact landmarks); pairwise ULRSSM FR from
``competitors_new/ulrssm/faces_xyz/spearman.csv`` (the variant of ``selection.json``). Delta: ICP mm - ICP cs
(``full_matrix/deltas.csv``, scala_allineamento step 1) and NoW metrical - NoW original (``protocols/deltas.csv``,
sign and CI inverted). NoW and ULRSSM are on the 99,000 rows without crop (same seed), not on the common mask
of the matrix (HIFI3D 98,224, FaceScape 88,724 rows).

Outputs in ``experiments/runs/evidence/size_share/``: ``gt_size.csv`` (domain x quantity, point and CI), ``methods.csv``
(domain x method / delta, point, CI, source), ``controls.json``, ``results.md``.
"""

from __future__ import annotations

import csv
import functools
import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
sys.path.insert(0, str(EXPERIMENTS / "full_matrix"))

import fm_eval as fm  # noqa: E402  (read only: rows, GT, views)

fp, be, blmm = fm.fp, fm.be, fm.blmm
REPO = fm.REPO
EV = fm.EV
OUT = EV / "size_share"
N_BOOT = 1000
FAMOS_SEED = 1234
VIEWS = fm.VIEWS                                       # hifi3d, facescape, faceverse, faceverse_neutral, famos
T1_SEED = {"hifi3d": 990708, "facescape": 796786, "faceverse": 271049, "faceverse_neutral": 271049, "famos": 1234}
FM_SP, FM_DL = EV / "full_matrix" / "spearman.csv", EV / "full_matrix" / "deltas.csv"
PR_SP, PR_DL = EV / "protocols" / "spearman.csv", EV / "protocols" / "deltas.csv"
ULR_SP = EV / "competitors_new" / "ulrssm" / "faces_xyz" / "spearman.csv"
# (key, label, source, filter); the value columns depend on the source
FM_COLS = (("oracle_size", "oracle size"), ("mm_rigid_icp_chamfer", "ICP mm"), ("cs_rigid_icp_chamfer", "ICP cs"),
           ("factorized_s1234|form", "d_F uncal. s1234"), ("factorized_s1234|form_cal", "d_F cal. s1234"),
           ("factorized_s2345|form", "d_F uncal. s2345"), ("factorized_s2345|form_cal", "d_F cal. s2345"))
GT_Q = ("quota_taglia", "quota_forma", "rho_fr_taglia", "rho_fr_forma", "cv_S", "sr_mediana", "sr_iqr")


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


# ------------------------------------------------------------------------------------------------ GT

def gt_view(view: str) -> tuple[dict, np.ndarray, int, dict]:
    """({fr, sr, S_i, S_j} on the pairs i < j, counts (1 + N_BOOT, n), seed, checks) of the domain."""
    src = "faceverse" if view == "faceverse_neutral" else view
    gset = blmm.VIEWS[src]["gt"]
    unit = {"fr": "mm_per_unit", "sr": "dP_per_unit"}
    G = {g: be.zsum.load_gt(be.EVAL_GT / f"{gset}_{g}.npz") for g in fp.GTS}
    U = {g: float(json.loads((be.EVAL_GT / f"{gset}_{g}.json").read_text())[unit[g]]) for g in fp.GTS}
    orc = fp.oracle_S(gset)
    ctrl = {"gt_set": gset, "units": U}
    if view == "famos":
        with np.load(blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
            subj = [str(x) for x in z["names"]]
        sys.path.insert(0, str(EXPERIMENTS / "famos"))
        import famos_eval as fe
        counts = np.concatenate([np.ones((1, len(subj)), np.int64), fe.bootstrap_counts(len(subj), N_BOOT, FAMOS_SEED)])
        seed = FAMOS_SEED
    else:
        rows, _, spread = fm.rows_view(view)
        subj = sorted(set(rows["subject_a"]) | set(rows["subject_b"]))
        seed = T1_SEED[view]
        rng = np.random.default_rng(seed)
        counts = np.stack([np.ones(len(subj), dtype=np.int64)] +
                          [np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj))
                           for _ in range(N_BOOT)])
        # check: the GT of the rows (normalized) is the per-subject-pair GT of here
        s2i = {s: k for k, s in enumerate(subj)}
        ra, rb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
        diff = {}
        for g in fp.GTS:
            Dg, pos = G[g]
            p = np.asarray([pos[s] for s in subj])
            diff[g] = float(np.nanmax(np.abs(Dg[p[ra], p[rb]] - rows[f"gt_{g}"].to_numpy(np.float64))))
        pairs = {(min(a, b), max(a, b)) for a, b in zip(ra, rb) if a != b}
        ctrl.update(rows=int(len(rows)), gt_rows_vs_identity_max_abs=diff, gt_spread_within_subject_pair=spread,
                    subject_pairs_in_rows=len(pairs), subjects_equal_blmm=subj == sorted(blmm.subjects(src)))
    i, j = np.triu_indices(len(subj), 1)
    out = {}
    for g in fp.GTS:
        Dg, pos = G[g]
        p = np.asarray([pos[s] for s in subj])
        out[g] = Dg[np.ix_(p, p)][i, j] * U[g]
    S = np.asarray([orc[s] for s in subj], np.float64)
    out.update(S=S, i=i, j=j)
    ctrl.update(n_subjects=len(subj), n_pairs=int(len(i)), seed=seed)
    return out, counts, seed, ctrl


def _wq(x: np.ndarray, w: np.ndarray, q) -> np.ndarray:
    """Quantiles of the rows repeated w times (as the ranks of ``fm_eval._rep``)."""
    return np.percentile(np.repeat(x, w), q)


def replicas(P: dict, counts: np.ndarray) -> dict:
    """{quantity: (1 + N_BOOT,)} with the weights c_i c_j on the pairs (c_i on the identities for the CV)."""
    from scipy.stats import rankdata
    S, i, j = P["S"], P["i"], P["j"]
    size = (S[i] - S[j]) ** 2
    shape = S[i] * S[j] * P["sr"] ** 2
    fr2 = P["fr"] ** 2
    V = {q: np.full(len(counts), np.nan) for q in GT_Q}
    for k, c in enumerate(counts):
        w = c[i].astype(np.int64) * c[j]
        keep = w > 0
        wk = w[keep]
        tot = (wk * fr2[keep]).sum()
        V["quota_taglia"][k] = (wk * size[keep]).sum() / tot
        V["quota_forma"][k] = (wk * shape[keep]).sum() / tot
        rf = rankdata(np.repeat(P["fr"][keep], wk))
        V["rho_fr_taglia"][k] = fp._pearson(rankdata(np.repeat(size[keep], wk)), rf)
        V["rho_fr_forma"][k] = fp._pearson(rankdata(np.repeat(shape[keep], wk)), rf)
        m = (c * S).sum() / c.sum()
        V["cv_S"][k] = np.sqrt((c * (S - m) ** 2).sum() / c.sum()) / m
        q25, q50, q75 = _wq(P["sr"][keep], wk, [25, 50, 75])
        V["sr_mediana"][k], V["sr_iqr"][k] = q50, q75 - q25
    return V


def kendall_error(P: dict) -> dict:
    S, i, j = P["S"], P["i"], P["j"]
    fr2 = P["fr"] ** 2
    err = np.abs((S[i] - S[j]) ** 2 + S[i] * S[j] * P["sr"] ** 2 - fr2) / fr2
    return {"kendall_err_rel_mediana": float(np.median(err)), "kendall_err_rel_max": float(err.max()),
            "kendall_err_rel_p95": float(np.percentile(err, 95))}


# ---------------------------------------------------------------------------------- methods (from the CSVs)

@functools.lru_cache(maxsize=None)
def _rows(p: Path) -> list[tuple[int, dict]]:
    with open(p, newline="") as f:
        return [(n, r) for n, r in enumerate(csv.DictReader(f), 2)]


def _one(rows, p: Path, **kw) -> tuple[int, dict] | None:
    hits = [(n, r) for n, r in rows if all(r.get(k) == v for k, v in kw.items())]
    if len(hits) > 1:
        raise SystemExit(f"{rel(p)}: more rows for {kw}: {[n for n, _ in hits]}")
    return hits[0] if hits else None


def method_records(view: str, seed: int) -> list[dict]:
    """Spearman with FR (without crop) and the two deltas 'keeps size - removes size', with the source file:line."""
    out = []

    def add(key, label, kind, hit, p, vcol, lcol, hcol, sign=1.0):
        if hit is None:
            out.append({"dominio": view, "chiave": key, "metodo": label, "tipo": kind, "punto": np.nan,
                        "ic_lo": np.nan, "ic_hi": np.nan, "n_righe": "", "seme": "", "fonte": "missing"})
            return
        n, r = hit
        v, lo, hi = (sign * float(r[c]) for c in (vcol, lcol, hcol))
        out.append({"dominio": view, "chiave": key, "metodo": label, "tipo": kind, "punto": v,
                    "ic_lo": min(lo, hi), "ic_hi": max(lo, hi), "n_righe": r.get("n_righe", r.get("n_rows", "")),
                    "seme": r.get("seme", r.get("seed", "")), "fonte": f"{rel(p)}:{n}"})

    sp = _rows(FM_SP)
    for c, lab in FM_COLS:
        add(c, lab, "rho", _one(sp, FM_SP, dominio=view, gt="fr", insieme_righe="nocrop", perturbazione="-",
                                passo="common", colonna=c), FM_SP, "rho", "ic_lo", "ic_hi")
    pr = _rows(PR_SP)
    for c, lab in (("now_original", "NoW original"), ("now_metrical", "NoW metrical")):
        add(c, lab, "rho", _one(pr, PR_SP, dominio=view, insieme_righe="nocrop", perturbazione="-", gt="fr",
                                kind="rho", colonna=c), PR_SP, "rho", "ic_lo", "ic_hi")
    ul = _rows(ULR_SP)
    add("ulrssm_pair_fr", "ULRSSM pairwise", "rho",
        _one(ul, ULR_SP, domain=view, group="nocrop", gt="fr", kind="rho", arm="baseline",
             distance="ULRSSM per pair, FR (mm)"), ULR_SP, "arm_point", "arm_ci_low", "arm_ci_high")
    dl = _rows(FM_DL)
    add("d_icp", "ICP mm - ICP cs", "delta",
        _one(dl, FM_DL, dominio=view, gt="fr", insieme_righe="nocrop", perturbazione="-", passo="common",
             tipo="scala_allineamento", colonna_a="mm_rigid_icp_chamfer", colonna_b="cs_rigid_icp_chamfer"),
        FM_DL, "delta", "ic_lo", "ic_hi")
    pd_ = _rows(PR_DL)
    add("d_now", "NoW metrical - NoW original", "delta",
        _one(pd_, PR_DL, dominio=view, insieme_righe="nocrop", perturbazione="-", gt="fr",
             tipo="NoW original - NoW metrical"), PR_DL, "delta", "ic_lo", "ic_hi", sign=-1.0)
    bad = [r["fonte"] for r in out if r["seme"] not in ("", str(seed))]
    if bad:
        raise SystemExit(f"{view}: seed different from {seed} in {bad}")
    return out


# ------------------------------------------------------------------------------------------- outputs

def ci(x: np.ndarray) -> tuple[float, float]:
    return fm.ci(x)


def f3(x: float, pct: bool = False) -> str:
    return "-" if not np.isfinite(x) else (f"{100 * x:.1f}" if pct else f"{x:.3f}")


def cell(r: dict, pct: bool = False) -> str:
    return f"{f3(r['punto'], pct)} [{f3(r['ic_lo'], pct)}, {f3(r['ic_hi'], pct)}]"


def write_md(G: list[dict], M: list[dict], K: dict, C: dict) -> None:
    g = {(r["dominio"], r["grandezza"]): r for r in G}
    m = {(r["dominio"], r["chiave"]): r for r in M}
    md = ["# Share of size in the FR GT, per domain (GT only)", "",
          "Generated by `experiments/size_share/size_share.py` (definitions in the docstring). Pairs of different identities at "
          "identity level, FR (mm) and SR (d_P) GT of `datasets/CANONICAL_GT/eval`, S = centroid size of FR. "
          f"95% percentile CI on {N_BOOT} replicates per subject, the same as the unified matrix (seed of the T1 "
          "of the domain; FaMoS `bootstrap_counts(15, 1000, 1234)`). FaceVerse neutral has the same keys and GT as "
          "FaceVerse with expressions: the numbers of the GT coincide. FaMoS TEST: 15 subjects, descriptive. "
          "No Ava-256.", "",
          "## Table", "",
          "Share of size = mean[(S_i - S_j)^2] / mean[FR^2] (%). rho = Spearman with the FR GT, rows without crop. "
          "Delta = 'keeps size' - 'removes it'.", "",
          "| domain | size share % | CV of S % | rho(FR, size) | rho(FR, shape) | oracle size | ICP mm | "
          "ICP cs | NoW orig. | NoW metr. | ULRSSM pair | d_F uncal. | d_F cal. | ICP mm - cs | NoW metr. - orig. |",
          "|---" * 15 + "|"]
    for v in VIEWS:
        md.append(f"| {fm.DOMAIN[v]} | {cell(g[(v, 'quota_taglia')], True)} | {cell(g[(v, 'cv_S')], True)} | "
                  f"{cell(g[(v, 'rho_fr_taglia')])} | {cell(g[(v, 'rho_fr_forma')])} | " +
                  " | ".join(cell(m[(v, k)]) for k in ("oracle_size", "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer",
                                                         "now_original", "now_metrical", "ulrssm_pair_fr",
                                                         "factorized_s1234|form", "factorized_s1234|form_cal",
                                                         "d_icp", "d_now")) + " |")
    md += ["", "d_F: factorized s1234 (s2345 in `methods.csv`). ICP, oracle and d_F on the common mask of the matrix "
           "(step `common`); NoW and ULRSSM on the 99,000 rows without crop of their CSVs (FaMoS 105), same seed.", "",
           "## GT per domain", "",
           "| domain | subjects | pairs | size share % | shape share % | SR median | SR IQR | Kendall: rel. err. "
           "median | p95 | max |", "|---" * 10 + "|"]
    for v in VIEWS:
        k = K[v]
        md.append(f"| {fm.DOMAIN[v]} | {C[v]['n_subjects']} | {C[v]['n_pairs']} | "
                  f"{cell(g[(v, 'quota_taglia')], True)} | {cell(g[(v, 'quota_forma')], True)} | "
                  f"{cell(g[(v, 'sr_mediana')])} | {cell(g[(v, 'sr_iqr')])} | {k['kendall_err_rel_mediana']:.2e} | "
                  f"{k['kendall_err_rel_p95']:.2e} | {k['kendall_err_rel_max']:.2e} |")
    md += ["", "Kendall error = |(S_i - S_j)^2 + S_i S_j d_SR^2 - FR^2| / FR^2 on the point: the rest is the centroid "
           "term of the robust rigid alignment (size share + shape share + centroid share = 1).", "",
           "## Checks", ""]
    for v in VIEWS:
        c = C[v]
        extra = "" if v == "famos" else (
            f", GT of the rows of the matrix against the per-subject-pair one: FR {c['gt_rows_vs_identity_max_abs']['fr']:.1e}, "
            f"SR {c['gt_rows_vs_identity_max_abs']['sr']:.1e} (normalized); subject pairs in the rows "
            f"{c['subject_pairs_in_rows']}; subjects = blmm.subjects: {c['subjects_equal_blmm']}")
        md.append(f"- {fm.DOMAIN[v]}: seed {c['seed']}, CV of S against `baselines_param/controls_e2.json` "
                  f"{c['cv_vs_controls_e2']:.1e}{extra}.")
    md += ["", "## Sources of the rho", "", "`methods.csv`, column `fonte` (file:line, line 1 = header).", ""]
    (OUT / "results.md").write_text("\n".join(md) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctrl_e2 = json.loads((EV / "baselines_param" / "controls_e2.json").read_text())
    G, M, K, C = [], [], {}, {}
    for v in VIEWS:
        P, counts, seed, ctrl = gt_view(v)
        V = replicas(P, counts)
        for q in GT_Q:
            lo, hi = ci(V[q])
            G.append({"dominio": v, "grandezza": q, "punto": float(V[q][0]), "ic_lo": float(lo), "ic_hi": float(hi),
                      "n_soggetti": ctrl["n_subjects"], "n_coppie": ctrl["n_pairs"], "seme": seed,
                      "n_boot": N_BOOT})
        K[v] = kendall_error(P)
        for k, x in K[v].items():
            G.append({"dominio": v, "grandezza": k, "punto": x, "ic_lo": np.nan, "ic_hi": np.nan,
                      "n_soggetti": ctrl["n_subjects"], "n_coppie": ctrl["n_pairs"], "seme": seed, "n_boot": 0})
        ctrl["cv_vs_controls_e2"] = abs(float(V["cv_S"][0]) - ctrl_e2["gt"][v]["S_cv"])
        C[v] = ctrl
        M += method_records(v, seed)
        print(f"[size-share] {v}: size share {100 * V['quota_taglia'][0]:.1f}% CV {100 * V['cv_S'][0]:.2f}% "
              f"Kendall max {K[v]['kendall_err_rel_max']:.1e}", flush=True)
    for name, R in (("gt_size.csv", G), ("methods.csv", M)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(R[0]))
            w.writeheader()
            w.writerows(R)
    (OUT / "controls.json").write_text(json.dumps(C, indent=1, default=float) + "\n")
    write_md(G, M, K, C)
    print(f"[size-share] wrote {rel(OUT)}", flush=True)


if __name__ == "__main__":
    main()

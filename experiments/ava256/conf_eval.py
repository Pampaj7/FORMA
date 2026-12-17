#!/usr/bin/env python3
"""Ava-256, confirmatory evaluation (PROTOCOL_CONFIRMATORY, sect. 5-8, 9.2): R1-R7 without R4 with the failed rows of the
per-pair methods at +inf, Holm with m = 9 per model seed, "unresolved" rule, reading of the two seeds; alongside, the
masked version (failed rows removed), R4 (crop group, descriptive from v5: outside the family), metrical NoW
against d_F and the Spearmans of the protocols (descriptive). Acceptance-tested on
HIFI3D with the SAME code (spec ``experiments/ava256/spec/hifi3d_full.json`` and ``hifi3d_det.json``, ``conf_shakedown.py``).

    v3_work/unified_gt/run.sh experiments/ava256/conf_eval.py --spec <json> --workers 64      (READS THE GTs of the domain)

With ``freeze`` in the spec, ``conf_common.verify`` (sect. 11) BEFORE reading any file of the domain.

Rows (sect. 5): pairs of different evaluated subjects a < b (sorted subjects) x ORDERED pairs of different topologies
(``zs_expr_summarize.TOPOLOGIES``); 200 subjects: 19,900 x 30 = 597,000. Groups like ``fm_eval.groups_of``: ``nocrop``
(no crop: ``nocrop_cross`` of the protocol), ``crop`` (one crop), ``all_cross``. With ``pairs`` in the spec (acceptance test
only) the rows of the subsample of ``conf_protocols.pairs_of``.

Columns (``columns`` of the spec), like those of the unified matrix: per seed calibrated d_F
(``factorized_<seed>|form_cal``, c of the spec), uncalibrated d_F (``|form``), d_P (``|shape``) from
``fact_paired.distances`` on the embeddings; ICP + Chamfer and per-pair NICP in mm and cs, NICP on template in mm (and cs,
descriptive) from ``fm_eval.geo_columns`` on the blmm matrices of the view (``blmm.register_spec``); original NoW,
metrical NoW, REALY, Stirling from the plug-ins (``fm_eval.plugin_columns``, ``D_mm``); R6 head (``head_<seed>|shape``,
d_F of the head ``|form`` descriptive) from ``conf_head.py``. GT: ``zs_summarize.load_gt`` of the files of the spec.

Replicates (sect. 6): 1000 over subjects, ``default_rng(boot_seed)`` on the sorted subjects, replicate 0 = the point; the same
in every group and for every column (``fm_eval.replicas``: Spearman weighted c_a c_b, ranks of the repeated rows).
Confirmatory reading: rows of the group with ALL the PER-MESH columns of the family finite (cal. d_F, d_P and head of the
two seeds, NICP on template in mm); a non-finite distance of a PER-PAIR method of the family (per-pair ICP and NICP
in mm and cs, original and metrical NoW) counts as +inf (maximum rank, mean ranks among the failed rows). Delta = a - b
replicate by replicate; 95% percentile CI; k = replicates with delta <= 0, p = k / 1000. Holm per seed on the 9 rules
(``RULES``; v5: R4 in ``DESC_RULES``, same deltas in ``deltas.csv`` with ``family`` False, no test): p sorted,
H(i) is rejected while 40 k(i) (m - i + 1) <= n (n = 1000: k (m - i + 1) <= 25); R3a, R3b, R7
(without seed) with the same p in both families. An unresolved rule or R6 with a non-converging fit stays in the
family with its p. Outcomes (sect. 6, 8): confirmed = Holm rejects and delta > 0 in both seeds (R3a, R3b, R7: in
both families); unresolved = rule of sect. 8 (``unresolved``), takes precedence; not confirmed = the rest.

Unresolved (sect. 8, 9.1), per group and method of the rule: failed meshes > 2% of the meshes of the topologies of the group
(per-mesh methods), rows with non-finite distance > 5% of the rows of the group (counted before the mask and the
+inf), detector fallbacks > ``conf_protocols.FALLBACK_MAX`` = 2% of the meshes of the group (protocols, R7 and
descriptive). Outputs in ``<evidence>/conf``: ``rules.csv``, ``deltas.csv``, ``spearman.csv``, ``controls.json``,
``results.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(EXPERIMENTS / "full_matrix"))
import conf_common as cc  # noqa: E402

SEEDS = ("s1234", "s2345")
GROUPS = ("nocrop", "crop", "all_cross")
# (rule, a, b, GT, group, per seed); delta = a - b, positive = a ahead
RULES = (("R1", "factorized_{s}|form_cal", "mm_rigid_icp_chamfer", "fr", "nocrop", True),
         ("R2a", "factorized_{s}|form_cal", "mm_nicp_template", "fr", "nocrop", True),
         ("R2b", "factorized_{s}|form_cal", "mm_nicp_p2tri", "fr", "nocrop", True),
         ("R3a", "mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer", "fr", "nocrop", False),
         ("R3b", "cs_rigid_icp_chamfer", "cs_nicp_p2tri", "fr", "nocrop", False),
         ("R5a", "factorized_{s}|shape", "cs_rigid_icp_chamfer", "sr", "nocrop", True),
         ("R5b", "factorized_{s}|shape", "cs_nicp_p2tri", "sr", "nocrop", True),
         ("R6", "head_{s}|shape", "factorized_{s}|shape", "sr", "nocrop", True),
         ("R7", "now_metrical", "now_original", "fr", "nocrop", False))
M_HOLM = len(RULES)                                    # v5: 9 (R4 outside the family)
# v5 (decision, before Ava-256): the crop group is descriptive only; R4 is computed and reported, without Holm
DESC_RULES = (("R4", "factorized_{s}|form_cal", "mm_rigid_icp_chamfer", "fr", "crop", True),)
PER_PAIR = ("mm_rigid_icp_chamfer", "cs_rigid_icp_chamfer", "mm_nicp_p2tri", "cs_nicp_p2tri", "now_original",
            "now_metrical")
PROTOCOLS = ("now_original", "now_metrical", "realy", "stirling")
MESH_FAIL_MAX, ROW_MISS_MAX = 0.02, 0.05


def family() -> tuple[list, list]:
    """(per-mesh columns, per-pair columns) of the confirmatory family."""
    mesh = [f"factorized_{s}|{d}" for s in SEEDS for d in ("form_cal", "shape")] + \
        [f"head_{s}|shape" for s in SEEDS] + ["mm_nicp_template"]
    return mesh, list(PER_PAIR)


# ------------------------------------------------------------------------------------------ rows and columns

def build_rows(s: dict, zes) -> dict:
    """Rows (sect. 5) on the ``zes.Index`` indices of the subjects of the spec."""
    subj = sorted(s["subjects"])
    if sorted(s["topologies"]) != sorted(zes.TOPOLOGIES):
        raise SystemExit(f"topologies {s['topologies']} different from {zes.TOPOLOGIES}")
    idx = zes.Index(subj)
    n = len(subj)
    i, j = np.triu_indices(n, 1)
    sa, sb, ia, ib, ta, tb = [], [], [], [], [], []
    for x in zes.TOPOLOGIES:
        for y in zes.TOPOLOGIES:
            if x == y:
                continue
            sa.append(i), sb.append(j), ia.append(idx.rows(x)[i]), ib.append(idx.rows(y)[j])
            ta.append(np.full(len(i), x)), tb.append(np.full(len(i), y))
    R = {"idx": idx, "subjects": subj, **{k: np.concatenate(v) for k, v in
                                          (("sa", sa), ("sb", sb), ("ia", ia), ("ib", ib), ("ta", ta), ("tb", tb))}}
    if s.get("pairs"):                                   # subsample (acceptance test): the pairs of conf_protocols
        import conf_protocols as cp
        import pr_common as pc
        items = pc.view(s["name"], Path(s["_path"]))["items"]
        pi, pj = cp.pairs_of(s, items)
        pos = np.asarray([idx.pos[(x, t)] for x, t, _ in items])
        sub = np.zeros((len(idx.keys), len(idx.keys)), bool)
        sub[pos[pi], pos[pj]] = sub[pos[pj], pos[pi]] = True
        keep = sub[R["ia"], R["ib"]]
        R.update({k: R[k][keep] for k in ("sa", "sb", "ia", "ib", "ta", "tb")})
        R["subsample_pairs"] = int(len(pi))
    return R


def gt_columns(s: dict, R: dict, zsum) -> dict:
    out = {}
    for g in ("fr", "sr"):
        D, pos = zsum.load_gt(cc.rp(s["gt"][g]))
        k = np.asarray([pos[x] for x in R["subjects"]])
        out[g] = D[k[R["sa"]], k[R["sb"]]]
    return out


def embeddings(path: Path, idx) -> tuple[np.ndarray, Path]:
    """Z on the keys of idx (store with ``subjects``/``topologies`` or ``files``), checkpoint."""
    with np.load(path, allow_pickle=True) as z:
        if "files" in z.files:
            keys = [tuple(Path(str(f)).name[:-4].split("_GTready_", 1)) for f in z["files"]]
        else:
            keys = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
        Z, ck = np.asarray(z["Z"], np.float64), Path(str(z["checkpoint"]))
    pos = {k: r for r, k in enumerate(keys)}
    miss = [k for k in idx.keys if k not in pos]
    if miss:
        raise SystemExit(f"{path}: {len(miss)} meshes missing (e.g. {miss[:2]})")
    return Z[[pos[k] for k in idx.keys]], ck


def model_columns(s: dict, R: dict, fp) -> tuple[dict, dict, dict]:
    """cal. d_F, uncal. d_F, d_P per seed (``fact_paired.distances`` on the rows); R6 head; failed meshes."""
    import conf_head as ch
    cols, failed, info = {}, {}, {}
    for sd in SEEDS:
        m = s["columns"]["models"][f"factorized_{sd}"]
        Z, ck = embeddings(cc.rp(m["embeddings"]), R["idx"])
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{sd}: embedding with checkpoint {ck}, expected {m['checkpoint']}")
        bad = ~np.isfinite(Z).all(1)
        d = fp.distances(Z, R["ia"], R["ib"], ck, (float(m["c"]), float(m["c"])))
        for k in ("form_cal", "form", "shape"):
            cols[f"factorized_{sd}|{k}"] = d[k]
            failed[f"factorized_{sd}|{k}"] = bad
        import diag
        dpu = diag.dp_per_unit(ck)
        info[sd] = {"embeddings": m["embeddings"], "c": float(m["c"]), "dp_per_unit": dpu, "meshes_failed": int(bad.sum())}
        if abs(dpu - float(s["columns"]["dp_per_unit"])) > 0:
            raise SystemExit(f"{sd}: dp_per_unit {dpu} different from that of the spec")
        hp = (s["columns"].get("heads") or {}).get(f"factorized_{sd}")
        if hp:
            h, c, meta = ch.load_head(cc.rp(hp))
            ch.check_host(meta, s["head"]["node"])                     # v7: R6 only from the mandated node
            if Path(meta["checkpoint"]).resolve() != ck.resolve() or meta["dpu"] != dpu:
                raise SystemExit(f"{sd}: head with checkpoint or dp_per_unit different from the embeddings")
            X = Z[:, 1:] * dpu
            S_ = np.exp(Z[:, 0])
            dh = h.dist(X[R["ia"]], X[R["ib"]])
            Sa, Sb = S_[R["ia"]], S_[R["ib"]]
            cols[f"head_{sd}|shape"] = dh
            cols[f"head_{sd}|form"] = np.sqrt((Sa - Sb) ** 2 + Sa * Sb * (c * dh) ** 2)
            failed[f"head_{sd}|shape"] = failed[f"head_{sd}|form"] = bad
            info[sd]["head"] = {"path": hp, **meta}
    return cols, failed, info


def geo_and_protocols(s: dict, R: dict, fm, blmm) -> tuple[dict, dict, dict]:
    """Columns of blmm (``fm_eval.geo_columns``) and of the protocols (``fm_eval.plugin_columns``); failed meshes of the NICP
    on template."""
    name = blmm.register_spec(s["_path"])
    if s["columns"].get("blmm_root"):
        blmm.VIEWS[name]["out"] = cc.rp(s["columns"]["blmm_root"])
    G = fm.geo_columns(name, R["idx"])
    cols = {c: M[R["ia"], R["ib"]] for c, M in G.items()}
    failed = {c: ~np.isfinite(M).any(1) for c, M in G.items() if "template" in c}
    pr = s["columns"]["protocols"]
    dirs = [(m, cc.rp(pr["root"]) / m / pr.get("variant", "")) for m in PROTOCOLS]
    P, _, missing = fm.plugin_columns(pr.get("view", s["name"]), R["idx"].keys, dirs)
    for m in PROTOCOLS:
        if f"plugin:{m}|mm" in P:
            cols[m] = P[f"plugin:{m}|mm"][R["ia"], R["ib"]]
    info = {"blmm_root": str(blmm.view_root(name)), "geo": sorted(G), "protocols": {"dirs": [str(d) for _, d in dirs],
                                                                                    "missing": missing}}
    return cols, failed, info


def fallback_of(s: dict) -> dict | None:
    """{topology: meshes with detector fallback} from ``conf_protocols.py detprep`` (None: exact landmarks, acceptance test)."""
    p = s["columns"]["protocols"].get("fallback")
    if not p:
        return None
    return json.loads(cc.rp(p).read_text())["det_fallback"]


# ------------------------------------------------------------------------------------------ unresolved

def unresolved(col: str, gname: str, R: dict, X: dict, failed: dict, fb: dict | None, topos) -> list:
    """Reasons of sect. 8 / 9.1 for the column in the group (empty list = resolved)."""
    from conf_protocols import FALLBACK_MAX
    gt_ = [t for t in topos if gname != "nocrop" or t != "crop"]
    rows = group_rows(R, gname, np.ones(len(R["sa"]), bool))
    why = []
    miss = float((~np.isfinite(X[col][rows])).mean())
    if miss > ROW_MISS_MAX:
        why.append(f"non-finite rows {miss:.2%} > {ROW_MISS_MAX:.0%}")
    if col in failed:
        k = np.asarray([t in gt_ for _, t in R["idx"].keys])
        fr = float(failed[col][k].mean())
        if fr > MESH_FAIL_MAX:
            why.append(f"mesh fallite {fr:.2%} > {MESH_FAIL_MAX:.0%}")
    if col in PROTOCOLS and fb is not None:
        f = sum(fb.get(t, 0) for t in gt_) / (len(gt_) * len(R["subjects"]))
        if f > FALLBACK_MAX:
            why.append(f"detector fallbacks {f:.2%} > {FALLBACK_MAX:.0%}")
    return why


def group_rows(R: dict, gname: str, mask: np.ndarray) -> np.ndarray:
    crop = (R["ta"] == "crop") | (R["tb"] == "crop")
    cross = (R["ta"] != R["tb"]) & mask
    return np.flatnonzero({"nocrop": cross & ~crop, "crop": cross & crop, "all_cross": cross}[gname])


# ------------------------------------------------------------------------------------------ readings

def reading(X: dict, gt: dict, R: dict, mask: np.ndarray, methods: list, counts, workers: int, fm) -> tuple[dict, dict]:
    groups = {(g, "-"): group_rows(R, g, mask) for g in GROUPS}
    V = fm.replicas({m: X[m] for m in methods}, gt, R["sa"], R["sb"], counts, groups, methods, workers)
    return {g: V[:, k] for k, g in enumerate(GROUPS)}, {g: len(r) for g, r in zip(GROUPS, groups.values())}


def delta(V: dict, mi: dict, g: str, gt: str, a: str, b: str) -> dict:
    ti = ("fr", "sr").index(gt)
    d = V[g][:, ti, mi[a]] - V[g][:, ti, mi[b]]
    bb = d[1:][np.isfinite(d[1:])]
    lo, hi = np.percentile(bb, [2.5, 97.5]) if len(bb) else (np.nan, np.nan)
    return {"rho_a": float(V[g][0, ti, mi[a]]), "rho_b": float(V[g][0, ti, mi[b]]), "delta": float(d[0]),
            "ic_lo": float(lo), "ic_hi": float(hi), "k_le0": int((bb <= 0).sum()), "n_boot": int(len(bb)),
            "p_le0": float((bb <= 0).mean()) if len(bb) else np.nan}


def holm(ps: list) -> dict:
    """{rule: (position i, threshold, rejected)} on the (rule, k, n) of a family; integer rule 40 k (m-i+1) <= n."""
    order = sorted(range(len(ps)), key=lambda q: ps[q][1] / ps[q][2])        # stable: on ties the order of the rules
    out, going = {}, True
    for i, q in enumerate(order, 1):
        rule, k, n = ps[q]
        ok = going and 40 * k * (M_HOLM - i + 1) <= n
        going = ok
        out[rule] = (i, 0.025 / (M_HOLM - i + 1), ok)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    t0 = time.time()
    s = cc.load(a.spec)
    if not s.get("shakedown") and not s.get("freeze"):
        raise SystemExit("spec without freeze and not an acceptance test")
    ver = cc.verify(s)                                              # BEFORE reading any file of the domain
    import fm_eval as fm                                            # fact_paired, blmm_eval, blmm read-only
    fp, be, blmm = fm.fp, fm.be, fm.blmm
    R = build_rows(s, be.zes)
    gt = gt_columns(s, R, be.zsum)
    X, failed, info_m = model_columns(s, R, fp)
    Xg, fg, info_g = geo_and_protocols(s, R, fm, blmm)
    X.update(Xg)
    failed.update(fg)
    fb = fallback_of(s)
    n = len(R["subjects"])
    rng = np.random.default_rng(int(s["boot_seed"]))
    counts = [np.ones(n, dtype=np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(a.n_boot)]
    mesh_cols, pair_cols = family()
    absent = [c for c in mesh_cols + pair_cols if c not in X]
    if absent and not s.get("shakedown"):
        raise SystemExit(f"family columns missing: {absent}")
    mesh_cols = [c for c in mesh_cols if c in X]
    pair_cols = [c for c in pair_cols if c in X]
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"])
    mask_c = gok & np.all([np.isfinite(X[c]) for c in mesh_cols], axis=0)
    mask_m = mask_c & np.all([np.isfinite(X[c]) for c in pair_cols], axis=0)
    Xc = {c: (np.where(np.isfinite(v), v, np.inf) if c in pair_cols else v) for c, v in X.items()}
    extra = [c for c in X if c not in mesh_cols + pair_cols and np.isfinite(X[c][mask_c]).all()]   # full descriptors
    meth = mesh_cols + pair_cols + extra
    mi = {m: k for k, m in enumerate(meth)}
    Vc, nc = reading(Xc, gt, R, mask_c, meth, counts, a.workers, fm)
    Vm, nm = reading(X, gt, R, mask_m, mesh_cols + pair_cols, counts, a.workers, fm)
    holes = {}                                                       # descriptors with holes: step on their rows
    for c in X:
        if c not in meth and np.isfinite(X[c][mask_c]).any():
            V2, n2 = reading(X, gt, R, mask_c & np.isfinite(X[c]), [c] + mesh_cols[:4], counts, a.workers, fm)
            holes[c] = (V2, n2)
    topos = list(be.zes.TOPOLOGIES)
    # ---------------------------------------------------------------- rules
    recs, dl = [], []
    for rule, ra, rb, g_, grp, per_seed in RULES:
        for sd in (SEEDS if per_seed else ("-",)):
            ca, cb = ra.format(s=sd), rb.format(s=sd)
            base = {"regola": rule, "seme": sd, "gt": g_, "group": grp, "colonna_a": ca, "colonna_b": cb}
            if ca not in mi or cb not in mi:
                recs.append({**base, "assente": True, "k_le0": a.n_boot, "n_boot": a.n_boot, "p_le0": 1.0,
                             "non_risolto": "", "note": "column absent from the spec (shakedown only): p = 1"})
                continue
            d = delta(Vc, mi, grp, g_, ca, cb)
            why = unresolved(ca, grp, R, X, failed, fb, topos) + unresolved(cb, grp, R, X, failed, fb, topos)
            nota = ""
            if ca.startswith("head_") and not info_m[sd]["head"]["success"]:
                nota = "head fit not converged (success = False): it stays in the family with its p"
            recs.append({**base, "assente": False, **d, "n_righe": nc[grp], "non_risolto": "; ".join(why), "note": nota})
            dm = delta(Vm, {m: k for k, m in enumerate(mesh_cols + pair_cols)}, grp, g_, ca, cb)
            dl += [{"lettura": "confirmatory (+inf)", **base, **d, "n_righe": nc[grp], "non_risolto": "; ".join(why),
                    "family": True},
                   {"lettura": "masked (descriptive)", **base, **dm, "n_righe": nm[grp], "family": True}]
    for rule, ra, rb, g_, grp, per_seed in DESC_RULES:              # v5: outside the family, delta and CI only
        for sd in (SEEDS if per_seed else ("-",)):
            ca, cb = ra.format(s=sd), rb.format(s=sd)
            if ca not in mi or cb not in mi:
                continue
            base = {"regola": rule, "seme": sd, "gt": g_, "group": grp, "colonna_a": ca, "colonna_b": cb}
            why = unresolved(ca, grp, R, X, failed, fb, topos) + unresolved(cb, grp, R, X, failed, fb, topos)
            dm = delta(Vm, {m: k for k, m in enumerate(mesh_cols + pair_cols)}, grp, g_, ca, cb)
            dl += [{"lettura": "confirmatory (+inf)", **base, **delta(Vc, mi, grp, g_, ca, cb), "n_righe": nc[grp],
                    "non_risolto": "; ".join(why), "family": False},
                   {"lettura": "masked (descriptive)", **base, **dm, "n_righe": nm[grp], "family": False}]
    rules = pd.DataFrame(recs)
    for sd in SEEDS:                                                 # Holm per seed
        fam = rules[(rules["seme"] == sd) | (rules["seme"] == "-")]
        if len(fam) != M_HOLM:
            raise SystemExit(f"family {sd}: {len(fam)} hypotheses instead of {M_HOLM}")
        h = holm([(r.regola, int(r.k_le0), int(r.n_boot)) for r in fam.itertuples()])
        for rule, (i, thr, rej) in h.items():
            for q in rules.index[(rules["regola"] == rule) & rules["seme"].isin([sd, "-"])]:
                rules.loc[q, f"holm_i_{sd}"], rules.loc[q, f"holm_soglia_{sd}"] = i, thr
                rules.loc[q, f"holm_rejects_{sd}"] = rej
    esiti = {}
    for rule, *_rest in RULES:
        x = rules[rules["regola"] == rule]
        if x["assente"].any():
            esiti[rule] = "not computed (shakedown)"
            continue
        if (x["non_risolto"] != "").any():
            esiti[rule] = "unresolved"
            continue
        if (x["seme"] == "-").all():
            ok = bool(x["holm_rejects_s1234"].iloc[0]) and bool(x["holm_rejects_s2345"].iloc[0]) and x["delta"].iloc[0] > 0
        else:
            ok = all(bool(x[x["seme"] == sd][f"holm_rejects_{sd}"].iloc[0]) and x[x["seme"] == sd]["delta"].iloc[0] > 0
                     for sd in SEEDS)
        esiti[rule] = "confirmed" if ok else "not confirmed"
    rules["esito"] = rules["regola"].map(esiti)
    # ---------------------------------------------------------------- descriptive
    sp = []
    for lab, V, ns, cols_ in (("confirmatory (+inf)", Vc, nc, meth), ("masked (descriptive)", Vm, nm,
                                                                       mesh_cols + pair_cols)):
        for g in GROUPS:
            for ti, gt_ in enumerate(("fr", "sr")):
                for k, c in enumerate(cols_):
                    x = V[g][:, ti, k]
                    b = x[1:][np.isfinite(x[1:])]
                    sp.append({"lettura": lab, "group": g, "gt": gt_, "colonna": c, "rho": float(x[0]),
                               "ic_lo": float(np.percentile(b, 2.5)), "ic_hi": float(np.percentile(b, 97.5)),
                               "n_righe": ns[g], "non_risolto": "; ".join(unresolved(c, g, R, X, failed, fb, topos))})
    for c, (V2, n2) in holes.items():
        for g in GROUPS:
            for ti, gt_ in enumerate(("fr", "sr")):
                x = V2[g][:, ti, 0]
                b = x[1:][np.isfinite(x[1:])]
                sp.append({"lettura": "own rows (descriptive)", "group": g, "gt": gt_, "colonna": c,
                           "rho": float(x[0]), "ic_lo": float(np.percentile(b, 2.5)) if len(b) else np.nan,
                           "ic_hi": float(np.percentile(b, 97.5)) if len(b) else np.nan, "n_righe": n2[g],
                           "non_risolto": "; ".join(unresolved(c, g, R, X, failed, fb, topos))})
    for sd in SEEDS:                                                 # sect. 9.2: metrical NoW - d_F, two-sided CI
        for ref in (f"factorized_{sd}|form_cal", f"factorized_{sd}|form"):
            if "now_metrical" in mi and ref in mi:
                for g in GROUPS:
                    why = unresolved("now_metrical", g, R, X, failed, fb, topos) + unresolved(ref, g, R, X, failed, fb,
                                                                                            topos)
                    dl.append({"lettura": "Sec. 9.2 (descriptive)", "regola": "NoW metrical - d_F", "seme": sd,
                               "gt": "fr", "group": g, "colonna_a": "now_metrical", "colonna_b": ref,
                               **delta(Vc, mi, g, "fr", "now_metrical", ref), "n_righe": nc[g],
                               "non_risolto": "; ".join(why)})
    out = cc.evidence(s) / "conf"
    out.mkdir(parents=True, exist_ok=True)
    rules.to_csv(out / "rules.csv", index=False)
    pd.DataFrame(dl).to_csv(out / "deltas.csv", index=False)
    pd.DataFrame(sp).to_csv(out / "spearman.csv", index=False)
    ctrl = {"spec": s["_path"], "verify": ver, "boot_seed": int(s["boot_seed"]), "n_boot": a.n_boot,
            "subjects": n, "rows": int(len(R["sa"])), "rows_mask_confirmatory": int(mask_c.sum()),
            "rows_mask_masked": int(mask_m.sum()), "rows_by_group_confirmatory": nc, "rows_by_group_masked": nm,
            "rows_nonfinite_by_column": {c: int((~np.isfinite(v)).sum()) for c, v in X.items()},
            "meshes_failed_by_column": {c: int(v.sum()) for c, v in failed.items()}, "fallback": fb,
            "subsample_pairs": R.get("subsample_pairs"), "models": info_m, "geo_protocols": info_g,
            "absent_family_columns": absent, "esiti": esiti, "seconds": time.time() - t0,
            "modules_sha256": cc.loaded_modules(), **cc.stamp()}
    cc.atomic_json(out / "controls.json", ctrl)
    cc.atomic_json(out / "modules.json", {"modules_sha256": ctrl["modules_sha256"], "rules": "rules.csv", **cc.stamp()})
    write_results(out, rules, ctrl)
    print(f"[conf-eval] {s['name']}: {json.dumps(esiti)} ({time.time() - t0:.0f}s)", flush=True)


def write_results(out: Path, rules: pd.DataFrame, ctrl: dict) -> None:
    f3 = lambda x, lo, hi: f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]"      # noqa: E731
    L = ["# Confirmatory test: rules R1-R7", "", f"Generated by `experiments/ava256/conf_eval.py` (spec `{ctrl['spec']}`). "
         f"Replicate seed {ctrl['boot_seed']}, {ctrl['n_boot']} replicates, {ctrl['subjects']} subjects, rows "
         f"{ctrl['rows']} (confirmatory reading: {ctrl['rows_by_group_confirmatory']}). Confirmatory reading: failed "
         f"rows of the per-pair methods = +inf; Holm per seed with m = {M_HOLM} (R4, crop group: descriptive, outside "
         "the family, in `deltas.csv`).", "",
         "| rule | seed | delta [95% CI] | k (p) | Holm i / threshold / rejects | unresolved | outcome |",
         "|---|---|---|---|---|---|---|"]
    for r in rules.itertuples():
        if r.assente:
            L.append(f"| {r.regola} | {r.seme} | - | - | - | - | {r.esito} |")
            continue
        hs = [f"{int(getattr(r, f'holm_i_{sd}'))} / {getattr(r, f'holm_soglia_{sd}'):.4f} / "
              f"{'yes' if getattr(r, f'holm_rejects_{sd}') else 'no'}" for sd in SEEDS
              if r.seme in (sd, "-") and not pd.isna(getattr(r, f"holm_i_{sd}"))]
        L.append(f"| {r.regola} | {r.seme} | {f3(r.delta, r.ic_lo, r.ic_hi)} | {int(r.k_le0)} ({r.p_le0:.3f}) | "
                 f"{'; '.join(hs)} | {r.non_risolto or '-'} | {r.esito} |")
    L += ["", "Delta of the masked version, metrical NoW against d_F (sect. 9.2) and Spearman of the protocols: "
          "`deltas.csv`, `spearman.csv` (descriptive, not read).", ""]
    (out / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

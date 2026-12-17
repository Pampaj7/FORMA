#!/usr/bin/env python3
"""FORMA-DGCNN Compact: tables of ``design notes (not included)`` from the outputs already written (POST HOC,
DESCRIPTIVE; ``experiments/point_variants/PREREG_dgcnn_ava.md``). No new computation: CSV reads only. The text from
"## Lettura" onward is preserved (as in ``ma.write_md``).

    v3_work/unified_gt/run.sh experiments/point_variants/dgcnn/dg_report.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[2]
EV = REPO / "experiments/runs/evidence"
PH = EV / "posthoc/dgcnn"
SEEDS = (1234, 2345, 3456)
DG = [f"factorizeddgcnnpurenative_s{s}" for s in SEEDS]
DN = [f"factorizeddnrerun_s{s}" for s in SEEDS]
PAPER = ["factorized_s1234", "factorized_s2345"]
VIEWS = {"hifi3d": "HIFI3D", "facescape": "FaceScape dev", "faceverse": "FaceVerse expr.",
         "faceverse_neutral": "FaceVerse neutral", "famos": "FaMoS TEST"}
VIEWS_MM = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")


def f3(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def ic(r, k="rho", lo="ic_lo", hi="ic_hi", sign=False) -> str:
    if r is None:
        return "-"
    s = "+" if sign else ""
    return f"{r[k]:{s}.3f} [{r[lo]:{s}.3f}, {r[hi]:{s}.3f}]"


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def seeds_row(label: str, vals: list, refs: list) -> list:
    v = [x for x in vals if np.isfinite(x)]
    return [label] + [f3(x) for x in vals] + [f3(np.mean(v)) if len(v) == len(vals) else "-"] + refs


# ------------------------------------------------------------------------------------------- development

def dev() -> list:
    sp = pd.concat([pd.read_csv(EV / "point_variants/confirm/matrix/spearman.csv", dtype={"perturbazione": str})] +
                   [pd.read_csv(p, dtype={"perturbazione": str}) for p in [PH / "dev_famos/matrix/spearman.csv"]
                    if p.exists()])
    sp = sp[(sp.insieme_righe == "nocrop") & (sp.passo == "common")].drop_duplicates(["dominio", "gt", "colonna"])
    rho = {(r.dominio, r.gt, r.colonna): r.rho for r in sp.itertuples()}
    get = lambda v, g, c: rho.get((v, g, c), np.nan)  # noqa: E731
    rows = []
    for lab, g, r in (("FR, d_F cal.", "fr", "form_cal"), ("SR, d_P", "sr", "shape"), ("FR, d_F c = 1", "fr", "form")):
        for v, vl in VIEWS.items():
            dn = [get(v, g, f"{m}|{r}") for m in DN]
            rows.append(seeds_row(f"{lab} {vl}", [get(v, g, f"{m}|{r}") for m in DG],
                                  [f3(np.mean(dn)) if np.isfinite(dn).all() else "-"] +
                                  [f3(get(v, g, f"{m}|{r}")) for m in PAPER]))
    st = pd.read_csv(EV / "point_variants/confirm/rank_stability/summary_xdisc.csv")
    st = st[(st.sottoinsieme == "tutte") & (st.riferimento == "ref_fixed") & (st.metrica == "spearman")]
    sv = {(r.dominio, r.metodo): r.mediana for r in st.itertuples()}
    for r, rl in (("form_cal", "d_F"), ("shape", "d_P")):
        for v, vl in VIEWS.items():
            if v == "famos":
                continue
            dn = [sv.get((v, f"{m}|{r}"), np.nan) for m in DN]
            rows.append(seeds_row(f"xdisc stability {vl}, {rl}", [sv.get((v, f"{m}|{r}"), np.nan) for m in DG],
                                  [f3(np.mean(dn)) if np.isfinite(dn).all() else "-"] +
                                  [f3(sv.get((v, f"{m}|{r}"), np.nan)) for m in PAPER]))
    return ["## 1. Development: Spearman per seed and mean (nocrop set, common step)", "",
            "Sources: `point_variants/confirm/matrix` (3 seeds, job <job>) and, for FaMoS TEST, `posthoc/dgcnn/dev_famos` "
            "(this activity); ranking stability across discretizations `confirm/rank_stability` (rs.py xdisc, "
            "fixed reference, median per identity). DN rerun = DiffusionNet-Compact rerun from part A (mean "
            "of 3 seeds, same environment); Compact s1/s2 = FORMA-Compact of the paper. 95% CI per cell in `spearman.csv`.",
            ""] + table(["metric", "DGCNN s1234", "s2345", "s3456", "DGCNN mean", "DN rerun (mean)", "Compact s1",
                         "Compact s2"], rows) + [""]


# ------------------------------------------------------------------------------------------- cross-template

def cross_template() -> list:
    L = ["## 2. Cross-template (FR, d_F cal.; benchmark exclusions)", "",
         "`ct_cpu.py` per seed (`posthoc/dgcnn/ct/s<seed>/<source>`), seen templates bfm, ict, gnm; FORMA-Compact "
         "s1/s2 of the paper from `cross_template/` (same meshes and replicates); DN rerun from part A only `full`. "
         "same = same-native, cross = different topologies, delta = cross - same-transfer (95% CI), query invariance ALL.",
         ""]
    paper = {k: pd.read_csv(EV / f"cross_template/{k}.csv") for k in ("spearman", "deltas", "invariance")}
    dn = {}
    for s in SEEDS:
        for src in ("hifi3d", "facescape", "faceverse"):
            d = EV / f"backbone_ablation/compact/ct/factorizeddnrerun_s{s}/{src}"
            for k in paper:
                if (d / f"{k}.csv").exists():
                    dn.setdefault(k, []).append(pd.read_csv(d / f"{k}.csv"))
    dn = {k: pd.concat(v) for k, v in dn.items()}
    ours = {}
    for s in SEEDS:
        for src in ("hifi3d", "facescape", "faceverse"):
            d = PH / f"ct/s{s}/{src}"
            for k in paper:
                if (d / f"{k}.csv").exists():
                    ours.setdefault(k, []).append(pd.read_csv(d / f"{k}.csv"))
    if not ours:
        return L + ["(outputs not yet present)", ""]
    ours = {k: pd.concat(v) for k, v in ours.items()}

    def one(D, src, var, m):
        q = D["spearman"]
        q = q[(q.source == src) & (q.variant == var) & q.exclusions & (q["gt"] == "fr") & (q.method == m)]
        r = lambda k: q[q.set == k].rho.iloc[0] if (q.set == k).any() else np.nan  # noqa: E731
        d = D["deltas"]
        d = d[(d.source == src) & (d.variant == var) & d.exclusions & (d["gt"] == "fr") & (d.method == m) &
              (d.set == "cross") & (d.vs == "same_transfer")]
        a = D["invariance"]
        a = a[(a.source == src) & (a.variant == var) & a.exclusions & (a.method == m) & (a["query"] == "ALL")]
        return [r("same_native"), r("cross"), d.delta.iloc[0] if len(d) else np.nan, d.lo.iloc[0] if len(d) else np.nan,
                d.hi.iloc[0] if len(d) else np.nan, a.auc.iloc[0] if len(a) else np.nan,
                a.rank1.iloc[0] if len(a) else np.nan]

    rows = []
    for var in ("common", "full"):
        for src in ("hifi3d", "facescape", "faceverse"):
            vals = []
            for s in SEEDS:
                x = one(ours, src, var, f"bbc_factorizeddgcnnpurenative_s{s}|dF")
                vals.append(x)
                rows.append([var, src, f"DGCNN s{s}", f3(x[0]), f3(x[1]), f"{x[2]:+.3f} [{x[3]:+.3f}, {x[4]:+.3f}]",
                             f3(x[5]), f3(x[6])])
            mv = np.nanmean(np.asarray(vals, float), axis=0)
            rows.append([var, src, "**DGCNN mean**", f3(mv[0]), f3(mv[1]), f"{mv[2]:+.3f}", f3(mv[5]), f3(mv[6])])
            for m, lab in (("compact_s1234|dF", "Compact s1 (paper)"), ("compact_s2345|dF", "Compact s2 (paper)"),
                           ("icp", "ICP")):
                x = one(paper, src, var, m)
                rows.append([var, src, lab, f3(x[0]), f3(x[1]), f"{x[2]:+.3f} [{x[3]:+.3f}, {x[4]:+.3f}]", f3(x[5]),
                             f3(x[6])])
            if var == "full" and dn:
                xs = np.asarray([one(dn, src, var, f"bbc_factorizeddnrerun_s{s}|dF") for s in SEEDS], float)
                mv = np.nanmean(xs, axis=0)
                rows.append([var, src, "DN rerun (mean of 3 seeds)", f3(mv[0]), f3(mv[1]), f"{mv[2]:+.3f}", f3(mv[5]),
                             f3(mv[6])])
    return L + table(["variant", "source", "method", "same", "cross", "delta cross - same-transf.", "inv. AUC",
                      "inv. rank-1"], rows) + [""]


# ------------------------------------------------------------------------------------------- xtemplate stability

def rank_xt() -> list:
    L = ["## 3. Cross-template ranking stability (rs.py xtemplate, Spearman, median per identity [95% CI])", "",
         "Per seed (`posthoc/dgcnn/rank_stability/s<seed>`), fixed reference, all template pairs; "
         "FORMA-Compact s1 of the paper and ICP from `rank_stability/summary_xtemplate.csv`.", ""]
    P = pd.read_csv(EV / "rank_stability/summary_xtemplate.csv")
    ours = [pd.read_csv(PH / f"rank_stability/s{s}/summary_xtemplate.csv") for s in SEEDS
            if (PH / f"rank_stability/s{s}/summary_xtemplate.csv").exists()]
    if len(ours) < len(SEEDS):
        return L + ["(outputs not yet present)", ""]
    O = pd.concat(ours)
    sel = lambda T, d, m: T[(T.dominio == d) & (T.sottoinsieme == "tutte") & (T.riferimento == "ref_fixed") &  # noqa: E731
                            (T.metrica == "spearman") & (T.metodo == m)]
    rows = []
    for d in sorted(set(O.dominio)):
        for r, rl in (("dF", "d_F"), ("dP", "d_P")):
            vals = []
            cells = []
            for s in SEEDS:
                q = sel(O, d, f"bbc_factorizeddgcnnpurenative_s{s}|{r}")
                vals.append(q.mediana.iloc[0] if len(q) else np.nan)
                cells.append(ic(q.iloc[0], "mediana", "lo", "hi") if len(q) else "-")
            p = sel(P, d, f"compact_s1234|{r}")
            i = sel(O, d, "icp")
            rows.append([d, rl] + cells + [f3(np.mean(vals)), ic(p.iloc[0], "mediana", "lo", "hi") if len(p) else "-",
                                           ic(i.iloc[0], "mediana", "lo", "hi") if len(i) and r == "dF" else ""])
    return L + table(["source/variant", "reading", "DGCNN s1234", "s2345", "s3456", "mean", "Compact s1 (paper)",
                      "ICP"], rows) + [""]


# ------------------------------------------------------------------------------------------- mm

def mm() -> list:
    L = ["## 4. Agreement in mm (ma.py; d_F c cal. against FR, nocrop rows) [95% CI]", ""]
    if not (PH / "mm/agreement.csv").exists():
        return L + ["(outputs not yet present)", ""]
    A = pd.read_csv(PH / "mm/agreement.csv")
    Sz = pd.read_csv(PH / "mm/size.csv")
    Dl = pd.read_csv(PH / "mm/deltas.csv")
    pk = lambda T, **kw: {r["stat"]: r for _, r in T[np.logical_and.reduce([T[k] == v for k, v in kw.items()])].iterrows()}  # noqa: E731
    cols = DG + ["factorized_s1234", "factorized_s2345", "massive_open"]
    rows = []
    for v in [x for x in VIEWS_MM if x in set(A.dominio)]:
        for c in cols:
            q = pk(A, dominio=v, colonna=f"{c}|form_cal", righe="nocrop")
            z = pk(Sz, dominio=v, colonna=c, livello="per_identita")
            if not q:
                continue
            rows.append([v, c, ic(q["mdae"], "valore", "lo", "hi"), ic(q["mdre_pct"], "valore", "lo", "hi"),
                         ic(q["ccc"], "valore", "lo", "hi"), ic(q["slope"], "valore", "lo", "hi"),
                         ic(z["mae"], "valore", "lo", "hi") if z else "-"])
    L += table(["domain", "model", "MdAE mm", "MdRE %", "CCC", "Deming slope", "S per identity, MAE mm"], rows)
    if (PH / "mm/mean.csv").exists():
        Mn = pd.read_csv(PH / "mm/mean.csv")
        rng = lambda r: f"{r['min_seeds']:.3f}-{r['max_seeds']:.3f}"  # noqa: E731
        rows = []
        for v in [x for x in VIEWS_MM if x in set(Mn.dominio)]:
            q = pk(Mn, dominio=v, colonna="dgcnn_media3|form_cal", insieme="nocrop")
            z = pk(Mn, dominio=v, colonna="dgcnn_media3", insieme="per_mesh")
            rows.append([v] + [f"{ic(q[s], 'valore', 'lo', 'hi')} ({rng(q[s])})" for s in ("mdae", "mdre_pct", "bias_med", "ccc")]
                        + [f"{ic(z[s], 'valore', 'lo', 'hi')} ({rng(z[s])})" for s in ("mae", "bias_med")])
        L += ["", "Mean of the 3 seeds replicate by replicate (`mm/mean.csv`; same rows and replicates; in parentheses minimum and "
              "maximum over the seeds):", ""]
        L += table(["domain", "MdAE mm", "MdRE %", "bias mm", "CCC", "size per mesh, MAE mm", "size, bias mm"], rows)
    L += ["", "Paired deltas DGCNN - competitors that estimate FR (`confronto` rows; MdAE < 0 and CCC > 0 = DGCNN closer "
          "to FR):", ""]
    rows = []
    for (v, o, c), g in Dl[Dl.nostro.str.startswith("FORMA-DGCNN")].groupby(["dominio", "nostro", "concorrente"], sort=False):
        r = {x["stat"]: x for _, x in g.iterrows()}
        rows.append([v, o, c, ic(r["mdae"], "delta", "lo", "hi", True), ic(r["ccc"], "delta", "lo", "hi", True)])
    return L + table(["domain", "ours", "competitor", "delta MdAE mm", "delta CCC"], rows) + [""]


# ------------------------------------------------------------------------------------------- Ava-256

def ava() -> list:
    L = ["## 5. Ava-256, DESCRIPTIVE (confirmatory reading, nocrop, 398.000 rows, 1.000 replicates) [95% CI]", ""]
    if not (PH / "ava/deltas.csv").exists():
        c = PH / "ava/controls.json"
        return L + [f"(not completed: {json.loads(c.read_text()).get('esito') if c.exists() else 'outputs missing'})", ""]
    ctrl = json.loads((PH / "ava/controls.json").read_text())
    rep = ctrl["reproduction"]
    L += [f"**Reproduction of the frozen run (before reading DGCNN)**: R1 s1234 here "
          f"{rep['R1_s1234']['here'][0]:+.4f} [{rep['R1_s1234']['here'][1]:+.4f}, {rep['R1_s1234']['here'][2]:+.4f}] "
          f"against {rep['R1_s1234']['frozen'][0]:+.4f} [{rep['R1_s1234']['frozen'][1]:+.4f}, "
          f"{rep['R1_s1234']['frozen'][2]:+.4f}]; FORMA-Compact s1234 FR {rep['compact_s1234_fr']:.4f}; "
          f"{rep['spearman_vs_frozen']['n']} Spearman of the check, maximum deviation {rep['max_abs']:.1e}; rows "
          f"{rep['rows_nocrop']:,}. Job {ctrl['job']}, commit {ctrl['commit']}.", "",
          "DGCNN failures (non-finite embeddings, +inf on the rows): " +
          "; ".join(f"{k.split('_')[-1]} {v['mesh_non_finite']} mesh, {v['righe_nocrop_non_finite']} rows (c {v['c']:.4f})"
                    for k, v in ctrl["dgcnn"].items()) + ".", ""]
    S = pd.read_csv(PH / "ava/spearman.csv")
    sp = {(r.gt, r.colonna): r for r in S.itertuples()}
    name = {**{c: f"DGCNN s{c[-4:]}" for c in DG}, "dgcnn_media3": "DGCNN mean of 3 seeds", "dn_media2": "DN mean of 2 seeds",
            "factorized_s1234": "FORMA-DN Compact s1234", "factorized_s2345": "FORMA-DN Compact s2345"}
    rows = []
    for c, lab in name.items():
        fr, sr, c1 = (sp.get(("fr", f"{c}|form_cal")), sp.get(("sr", f"{c}|shape")), sp.get(("fr", f"{c}|form")))
        rows.append([lab] + [ic(x._asdict()) if x is not None else "-" for x in (fr, sr, c1)])
    for c, lab in (("mm_rigid_icp_chamfer", "ICP + Chamfer mm"), ("gnm_vb_comp", "GNM fit vB, S_B + k d_P"),
                   ("flame2023_vb_comp", "FLAME 2023 fit vB, S_B + k d_P"), ("gnm_vb_sr", "GNM fit vB, mesh SR"),
                   ("flame2023_vb_sr", "FLAME 2023 fit vB, mesh SR"), ("comp_icp_cs_est", "ICP cs + estimated size")):
        fr, sr = sp.get(("fr", c)), sp.get(("sr", c))
        rows.append([lab] + [ic(x._asdict()) if x is not None else "-" for x in (fr, sr)] + [""])
    L += ["### Spearman", ""] + table(["method", "FR (d_F cal.)", "SR (d_P)", "FR, d_F c = 1"], rows)
    D = pd.read_csv(PH / "ava/deltas.csv")
    lab = lambda c: next((v for k, v in name.items() if c.startswith(k + "|")), c)  # noqa: E731
    rows = [[r.gt.upper(), r.tipo, lab(r.colonna_a), lab(r.colonna_b) if "|" in r.colonna_b else r.colonna_b,
             f"{r.delta:+.3f} [{r.ic_lo:+.3f}, {r.ic_hi:+.3f}]", f"{r.p_le0:.3f}"] for r in D.itertuples()]
    return L + ["", "### Contrasts (a - b, replicate by replicate)", ""] + \
        table(["gt", "type", "a", "b", "delta [95% CI]", "fraction of replicates <= 0"], rows) + [""]


def verdict(d: float, lo: float, hi: float, thr: float) -> str:
    """Amendment of 28/10 (sec. 6 of PREREG_dgcnn_ava.md): paired 95% CI within +-threshold = "pari" (tie); point estimate
    within the threshold but wider CI = "inconclusive" (inconclusive); estimate outside = "diverso" (different)."""
    if -thr <= lo and hi <= thr:
        return "pari"
    return "inconclusive" if abs(d) <= thr else "diverso"


def equivalence() -> list:
    """Criterion of sec. 6, CURRENTLY ONLY INDICATIVE: DGCNN-Compact against DN-Compact (per seed and means)."""
    L = ["## 5b. Practical equivalence criterion (PREREG sec. 6): DGCNN-Compact against DN-Compact, INDICATIVE ONLY", "",
         "Thresholds: |delta Spearman FR| <= 0,05 (rows of `dg_ava.py`) and |delta MdAE d_F against FR| <= 0,15 mm (nocrop rows "
         "of `ma.ava_view`, `mm/deltas_models_ava.csv`); paired 95% CIs. The PRIMARY comparison (DGCNN-Open against "
         "DN-Open) comes with the Open model (expected on 6/11).", ""]
    if not ((PH / "ava/deltas.csv").exists() and (PH / "mm/deltas_models_ava.csv").exists()):
        return L + ["(outputs not yet present)", ""]
    D = pd.read_csv(PH / "ava/deltas.csv")
    M = pd.read_csv(PH / "mm/deltas_models_ava.csv")
    rows = []
    for a, b, lab in ((DG[0], "factorized_s1234", "s1234 - s1234"), (DG[1], "factorized_s2345", "s2345 - s2345"),
                      ("dgcnn_media3", "dn_media2", "mean of 3 seeds - mean of 2 seeds"),
                      ("dgcnn_media3", "massive_open", "mean of 3 seeds - Open-DN (secondario)"),
                      ("dgcnn_media3", "massive_main", "mean of 3 seeds - Full-DN (secondario)")):
        s = D[(D["gt"] == "fr") & (D.colonna_a == f"{a}|form_cal") & (D.colonna_b == f"{b}|form_cal")]
        m = M[(M.a == a) & (M.b == b) & (M.stat == "mdae")]
        if not (len(s) and len(m)):
            continue
        s, m = s.iloc[0], m.iloc[0]
        vs, vm = verdict(s.delta, s.ic_lo, s.ic_hi, 0.05), verdict(m.delta, m.lo, m.hi, 0.15)
        tot = "pari" if vs == vm == "pari" else "diverso" if "diverso" in (vs, vm) else "inconclusive"
        sec = "secondario" in lab
        rows.append([lab, f"{s.delta:+.3f} [{s.ic_lo:+.3f}, {s.ic_hi:+.3f}]", "-" if sec else vs,
                     f"{m.delta:+.3f} [{m.lo:+.3f}, {m.hi:+.3f}]", "-" if sec else vm, "-" if sec else f"**{tot}**"])
    return L + table(["comparison", "delta Spearman FR", "outcome", "delta MdAE mm", "outcome", "overall (indicative)"],
                     rows) + [""]


# ------------------------------------------------------------------------------------------- cost

def cost() -> list:
    L = ["## 6. End-to-end cost (V100 + Xeon 8168, protocol of cost_comparison_ext)", ""]
    d = EV / "cost_comparison_ext/dgcnn_pure"
    if not (d / "scale.csv").exists():
        return L + ["(outputs not yet present)", ""]
    syn = pd.read_csv(d / "sintesi.csv")
    sc = pd.read_csv(d / "scale.csv")
    ck = json.loads((d / "checks.json").read_text())
    rows = []
    for m in ("dgcnn_pure", "nostro_gpu", "nostro"):
        for ph in ("totale_cpu", "totale_gpu", "totale"):
            q = syn[(syn.method == m) & (syn.level == "mesh") & (syn.phase == ph) & (syn.group == "tutti")]
            if len(q):
                q = q.iloc[0]
                rows.append([m, ph, f"{1e3 * q['median']:.1f}", f"{1e3 * q['mean']:.1f}"])
    L += ["Per mesh (ms, 60 HIFI3D meshes, median over runs):", ""] + table(["method", "phase", "median ms", "mean ms"], rows)
    rows = [[f"{r.N:,}", f"{r.pairs:,}", r.method, f"{r.wall_s_16core_1gpu:,.1f}", f"{r.ratio_vs_nostro_gpu:,.3g}",
             f"{r.ratio_vs_dgcnn_pure:,.3g}"] for r in sc.itertuples()]
    L += ["", "Scale (linear EXTRAPOLATION from the measured times; wall-clock, 16 cores + 1 GPU, seconds):", ""] + \
        table(["N", "pairs", "method", "wall-clock s", "x nostro_gpu", "x dgcnn_pure"], rows)
    L += ["", f"Embedding check (GPU of this job against the development ones, native CPU): max |dZ| "
          f"{ck['Z_gpu_vs_parteA']['max_abs']:.2e}, d_F cal. max {ck['dF_cal_gpu_vs_parteA']['max_abs']:.2e}; native CPU "
          f"in the same frame as cc_pure against development {ck['Z_cpu_ricostruito_vs_parteA']['max_abs']:.2e}. Details in "
          "`cost_comparison_ext/dgcnn_pure/results.md`; `forma_dgcnn` rows in `cost_comparison_ext/scala_ext.csv`.", ""]
    return L


def cost_e2e() -> list:
    md = EV / "cost_comparison_ext/e2e_synth/results.md"
    if not md.exists():
        return ["## 6b. Measured end-to-end cost (10.000 synthetic meshes)", "", "(outputs not yet present)", ""]
    return ["## 6b. " + md.read_text().splitlines()[0].lstrip("# ")] + md.read_text().splitlines()[1:] + [""]


def main() -> None:
    L = ["# FORMA-DGCNN Compact: post hoc evaluations and Ava-256 (POST HOC, DESCRIPTIVE)", "",
         "Preregistration: `experiments/point_variants/PREREG_dgcnn_ava.md` (commit <commit>, before any Ava evaluation). "
         "Model: `factorizeddgcnnpure`, seeds 1234 / 2345 / 3456, `epoch072_ema.pth`, c per seed from the held-out "
         "calibration (0,4643 / 0,4569 / 0,4605), native sampling on CPU. Tables generated by "
         "`experiments/point_variants/dgcnn/dg_report.py`.", ""]
    for f in (dev, cross_template, rank_xt, mm, ava, equivalence, cost, cost_e2e):
        L += f()
    md = PH / "RESULTS.md"
    old = md.read_text() if md.exists() else ""
    tail = old[old.index("\n## Lettura"):] if "\n## Lettura" in old else ""
    md.write_text("\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))
    print(f"[dg-report] {md}")


if __name__ == "__main__":
    main()

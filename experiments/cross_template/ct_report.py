#!/usr/bin/env python3
"""results.md of the cross-template benchmark from the CSVs of ct_eval.py and ct_transfer.py summary (no new computation).

    v3_work/unified_gt/run.sh experiments/cross_template/ct_report.py [--tag _pilot]

Tables: residuals (source x template matrix, ``residuals.md``), checks (embedding, GT), seen templates (PLAN E3),
decision rule (E6), per source and variant methods x {same, cross, delta} with CI (declared reading), aggregate
invariance; per-template-pair matrices in ``pairs_<source>.md`` and ``invariance_<source>.md``; sensitivity analysis
without exclusions. The descriptive reading is in ``lettura.md`` (written by hand after the numbers) and is appended at the end.
Figure: ``fig_cross_template.png`` (invariance rank-1 per ordered template pair, common variant).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import ct_common as K

ENC = ("compact_s1234", "compact_s2345", "full", "open")
LAB = {"compact_s1234|dF": "Compact s1234, d_F cal.", "compact_s2345|dF": "Compact s2345, d_F cal.",
       "full|dF": "Full, d_F cal. (in domain)", "open|dF": "Open, d_F cal.",
       "compact_s1234|dP": "Compact s1234, d_P", "compact_s2345|dP": "Compact s2345, d_P",
       "full|dP": "Full, d_P (in domain)", "open|dP": "Open, d_P",
       "icp": "rigid ICP + Chamfer, mm (mean of the two directions)", "icp_ordered": "ICP, ordered rows",
       "nicp_template": "NICP on template, mm", "now": "metrical NoW, mm (oracle landmarks)"}
DECL = {"fr": ("compact_s1234|dF", "compact_s2345|dF", "full|dF", "open|dF", "icp", "nicp_template"),
        "sr": ("compact_s1234|dP", "compact_s2345|dP", "full|dP", "open|dP", "icp", "nicp_template")}
MAIN_INV = ("compact_s1234|dF", "open|dF", "full|dF", "icp", "nicp_template")


def f3(x, lo=None, hi=None, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    f = "{:+.3f}" if sign else "{:.3f}"
    return f.format(x) if lo is None else f"{f.format(x)} [{f.format(lo)}, {f.format(hi)}]"


def pick(df: pd.DataFrame, **kw) -> pd.DataFrame:
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def cell(q: pd.DataFrame, col: str = "rho", sign: bool = False) -> str:
    return f3(q[col].iloc[0], q["lo"].iloc[0], q["hi"].iloc[0], sign) if len(q) else "-"


def main_table(sp, de, source, g, variant) -> list[str]:
    L = ["| method | same-native | same-transferred | cross | delta cross - same-native | delta cross - same-transferred | "
         "cross, templates not seen by the encoder (ICP/NICP: rows of Compact s1234) | delta unseen (cross - same-transf.) |",
         "|---|---|---|---|---|---|---|---|"]
    s = pick(sp, source=source, gt=g, variant=variant, exclusions=True)
    d = pick(de, source=source, gt=g, variant=variant, exclusions=True)
    for m in DECL[g]:
        r = lambda k: s[(s.method == m) & (s.set == k)]  # noqa: E731
        dd = lambda a, b: d[(d.method == m) & (d.set == a) & (d.vs == b)]  # noqa: E731
        if r("same_native").empty:
            continue
        mm = m.split("|")[0] if "|" in m else "compact_s1234"     # ICP / NICP on the rows of Compact s1234
        un = f"cross_unseen:{mm}"
        dun = dd(f"cross_unseen:{mm}", f"same_transfer_unseen:{mm}")
        L.append(f"| {LAB[m]} | {cell(r('same_native'))} | {cell(r('same_transfer'))} | {cell(r('cross'))} | "
                 f"{cell(dd('cross', 'same_native'), 'delta', True)} | {cell(dd('cross', 'same_transfer'), 'delta', True)} | "
                 f"{cell(r(un))} | {cell(dun, 'delta', True)} |")
    n = s.drop_duplicates("set").set_index("set")["n_rows"].to_dict()
    L += ["", f"Rows: same-native {n.get('same_native', 0)}, same-transferred {n.get('same_transfer', 0)}, cross "
          f"{n.get('cross', 0)}; for the unseen templates: " + ", ".join(
              f"{m} {n.get(f'cross_unseen:{m}', 0)}" for m in ENC) + "."]
    return L


def decision(sp, de, iv, rl, sources) -> list[str]:
    """Rule E6 + E4c-3: common variant, templates not seen by the encoder, FR, cal. d_F; for every source delta
    (cross - same-transferred) of the encoder and of the ICP on the same rows, invariance AUC of the encoder and of the ICP on the
    same blocks and their difference. It holds if in all sources: delta lower bound >= -0.05, AUC lower bound >= 0.95,
    AUC difference encoder - ICP lower bound >= -0.02."""
    L = ["| encoder | source | encoder delta [CI] | ICP delta same rows [CI] | encoder AUC [CI] | ICP AUC same "
         "blocks [CI] | AUC encoder - ICP [CI] | AUC encoder - floor [CI] | criteria |", "|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for m in ENC:
        ok_all = True
        for s in sources:
            a, b = f"cross_unseen:{m}", f"same_transfer_unseen:{m}"
            q = dict(source=s, gt="fr", variant="common", exclusions=True, set=a, vs=b)
            d = pick(de, method=f"{m}|dF", **q)
            di = pick(de, method="icp", **q)
            ae = pick(iv, source=s, variant="common", exclusions=True, method=f"{m}|dF", query=f"unseen:{m}")
            ai = pick(iv, source=s, variant="common", exclusions=True, method="icp", query=f"unseen:{m}")
            r = pick(rl, source=s, variant="common", exclusions=True, method=f"{m}|dF", blocks=f"unseen:{m}")
            ri = r[r.vs.str.startswith("icp ")]
            rf = r[r.vs.str.contains("pavimento")]
            auc = lambda x: f3(x.auc.iloc[0], x.auc_lo.iloc[0], x.auc_hi.iloc[0]) if len(x) else "-"  # noqa: E731
            c = [bool(len(d) and d.lo.iloc[0] >= -0.05), bool(len(ae) and ae.auc_lo.iloc[0] >= 0.95),
                 bool(len(ri) and ri.lo.iloc[0] >= -0.02)]
            ok_all &= all(c)
            L.append(f"| {LAB[f'{m}|dF']} | {s} | {cell(d, 'delta', True)} | {cell(di, 'delta', True)} | {auc(ae)} | "
                     f"{auc(ai)} | {cell(ri, 'delta_auc', True)} | {cell(rf, 'delta_auc', True)} | "
                     f"{'/'.join('ok' if x else 'NO' for x in c)} |")
        verdict[m] = ok_all
    L += ["", "Criteria, in order: delta >= -0.05; AUC >= 0.95; AUC encoder - ICP >= -0.02 (lower bounds of the 95% "
          "CIs). **Holds (E6 + E4c-3), all sources:** " + ", ".join(f"{m} {'SI' if v else 'NO'}" for m, v in verdict.items())]
    return L


def secondary(de, sources) -> list[str]:
    """S1 and S3 (post hoc, after the results): FR, common support, cal. d_F; ICP on the same rows."""
    L = ["| method | source | E6: cross_unseen - same_transfer_unseen | S1: without native side | S3: templates not seen "
         "by any encoder |", "|---|---|---|---|---|"]
    for m in [f"{e}|dF" for e in ENC] + ["icp"]:
        e = m.split("|")[0] if "|" in m else "compact_s1234"
        for s in sources:
            q = dict(source=s, gt="fr", variant="common", exclusions=True, method=m)
            d0 = pick(de, set=f"cross_unseen:{e}", vs=f"same_transfer_unseen:{e}", **q)
            d1 = pick(de, set=f"cross_unseen_transf:{e}", vs=f"same_transfer_unseen:{e}", **q)
            d3 = pick(de, set="S3_cross", vs="S3_same_transfer", **q)
            L.append(f"| {LAB[m]}{' (righe di Compact s1234 per E6/S1)' if m == 'icp' else ''} | {s} | "
                     f"{cell(d0, 'delta', True)} | {cell(d1, 'delta', True)} | {cell(d3, 'delta', True)} |")
    fails = {}
    for e in ENC:
        for s in sources:
            q = dict(source=s, gt="fr", variant="common", exclusions=True, method=f"{e}|dF")
            for tag, a, b in (("S1", f"cross_unseen_transf:{e}", f"same_transfer_unseen:{e}"),
                              ("S3", "S3_cross", "S3_same_transfer")):
                d = pick(de, set=a, vs=b, **q)
                if len(d) and d.lo.iloc[0] < -0.05:
                    fails.setdefault(e, []).append(f"{tag} {s}")
    L += ["", "Lower bound of the CI < -0.05 (threshold of E6 applied to the secondary analyses): " +
          ("; ".join(f"{e}: {', '.join(v)}" for e, v in fails.items()) if fails else "none") + "."]
    return L


def pair_matrix(sp, de, source, g, m) -> list[str]:
    s = pick(sp, source=source, gt=g, method=m, variant="common", exclusions=True)
    s = s[s.set.str.startswith("pair:")]
    if s.empty:
        return []
    d = pick(de, source=source, gt=g, method=m, variant="common", exclusions=True)
    tp = sorted({t for k in s.set for t in k[5:].split("|")})
    M = pd.DataFrame("-", index=tp, columns=tp)
    Dm = pd.DataFrame("-", index=tp, columns=tp)
    for _, r in s.iterrows():
        a, b = r.set[5:].split("|")
        M.loc[a, b] = M.loc[b, a] = f"{r.rho:.3f}"
    for _, r in d[d.vs == "mean of the two same-template"].iterrows():
        a, b = r.set[5:].split("|")
        Dm.loc[a, b] = Dm.loc[b, a] = f"{r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
    return [f"### {LAB[m]}, GT {g.upper()}: Spearman (diagonal = same template)", "", M.to_markdown(), "",
            f"### {LAB[m]}, GT {g.upper()}: pair(A, B) - 1/2 [pair(A, A) + pair(B, B)]", "", Dm.to_markdown(), ""]


def inv_tables(iv, source, variant) -> tuple[list[str], list[str]]:
    s = pick(iv, source=source, variant=variant, exclusions=True)
    agg = s[s.gallery == "ALL"]
    L = ["| method | aggregate | blocks | gallery (min-max) | AUC [CI] (min block) | rank-1 [CI] (min block) | "
         "median genuine | median impostor | ratio [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for m in LAB:
        qs = ["ALL", f"unseen:{m.split('|')[0]}" if "|" in m else "", "S3 unseen by any", "trasferiti",
              f"{K.SOURCES[source][1]} (native)", "pavimento native-autotrasferito"]
        for qn in [q for q in qs if q]:
            a = agg[(agg.method == m) & (agg["query"] == qn)]
            if a.empty:
                continue
            a = a.iloc[0]
            L.append(f"| {LAB[m]} | {qn} | {int(a.n_blocks)} | {int(a.gallery_min)}-{int(a.gallery_max)} | "
                     f"{f3(a.auc, a.auc_lo, a.auc_hi)} ({a.auc_min_block:.3f}) | "
                     f"{f3(a.rank1, a.rank1_lo, a.rank1_hi)} ({a.rank1_min_block:.3f}) | {a.gen_med:.3g} | "
                     f"{a.imp_med:.3g} | {f3(a.ratio, a.ratio_lo, a.ratio_hi)} |")
    blk = s[s.gallery != "ALL"]
    if len(blk):
        gtm = blk.drop_duplicates(["query", "gallery"])["gt_fr_impostor_median_mm"]
        L += ["", f"Scale: GT FR between different identities, median {gtm.median():.2f} mm (per block {gtm.min():.2f}-"
              f"{gtm.max():.2f}); the genuine GT distance is 0. The genuine/impostor distances of the d_F encoders and of the readings in mm "
              "are in mm; d_P is dimensionless."]
    P = []
    for m in LAB:
        b = blk[blk.method == m]
        if b.empty:
            continue
        for key, title in (("rank1", "rank-1"), ("auc", "AUC"), ("ratio", "genuine / impostor ratio")):
            M = b.pivot_table(index="query", columns="gallery", values=key)
            P += [f"### {LAB[m]}: {title} (rows = template of the query, columns = gallery)", "",
                  M.to_markdown(floatfmt=".3f"), ""]
    return L, P


def seen_table() -> list[str]:
    tp = list(K.TEMPLATES)
    L = ["| encoder | " + " | ".join(tp) + " |", "|---|" + "---|" * len(tp)]
    for m in ENC:
        L.append(f"| {m} | " + " | ".join("seen" if t in K.SEEN[m] else "-" for t in tp) + " |")
    return L + ["", "`<native>_nicp` like its template. Full: FaceScape and FaceVerse seen as generators but on the "
                "decimated working topology of the stream (PLAN E3). Multiface = Ava-256 topology (no Ava data read)."]


def figure(iv, sources, tag) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MAIN_INV if m in set(iv.method)]
    fig, axs = plt.subplots(len(sources), len(ms), figsize=(3.2 * len(ms), 3.0 * len(sources)), squeeze=False)
    im = None
    for i, s in enumerate(sources):
        for j, m in enumerate(ms):
            b = pick(iv, source=s, method=m, variant="common", exclusions=True)
            b = b[b.gallery != "ALL"]
            ax = axs[i, j]
            if b.empty:
                ax.axis("off")
                continue
            M = b.pivot_table(index="query", columns="gallery", values="rank1")
            im = ax.imshow(M.values, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(M.columns)), M.columns, rotation=90, fontsize=6)
            ax.set_yticks(range(len(M.index)), M.index, fontsize=6)
            ax.set_title(f"{s}: {LAB[m]}", fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.6, label="rank-1 (same identity in another template)")
    name = f"fig_cross_template{tag}.png"
    fig.savefig(K.OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", default="")
    a = p.parse_args()
    sp = pd.read_csv(K.OUT / f"spearman{a.tag}.csv")
    de = pd.read_csv(K.OUT / f"deltas{a.tag}.csv")
    iv = pd.read_csv(K.OUT / f"invariance{a.tag}.csv")
    rl = pd.read_csv(K.OUT / f"relative{a.tag}.csv")
    ctrl = json.loads((K.OUT / f"controls{a.tag}.json").read_text())
    sources = [s for s in K.SOURCES if s in set(sp.source)]
    L = ["# Cross-template benchmark: results (DESCRIPTIVE, post hoc)", "",
         "Plan: `experiments/cross_template/PLAN.md` (written before the numbers, amendments E1-E9 before any number of the "
         "methods). Code: `ct_transfer.py` (templates and transfers), `ct_embed.py` (encoders), `ct_pairs.py` (ICP, "
         "NICP on template, NoW), `ct_eval.py` (metrics), `ct_report.py` (this file). Jobs and times in `design notes (not included)`.", "",
         "The test is the SAME surface resampled, cropped and smoothed by the NICP on another connectivity: it validates "
         "the independence from the connectivity, not independently registered data. Main analysis: common-support "
         "variant (`common`).", "",
         "ORACLES (equal advantages for all methods): the crop to the common region uses the points of the unified GT, "
         "i.e. the registration of the GT; the 7 NoW landmarks are those of the original, projected. Invariance "
         "rank-1: the CI resamples only the queries (fixed gallery), so it is narrow.", ""]
    res = K.OUT / "residuals.md"
    if res.exists():
        L += ["## 1. Residuals of the transfers", ""] + res.read_text().split("\n")[2:] + [""]
    L += ["## 2. Templates seen in training (PLAN E3)", ""] + seen_table() + [""]
    L += ["## 3. Checks", ""]
    for s in sources:
        e = K.OUT / f"embed_control_{s}.json"
        if e.exists():
            L += [f"- embedding, {s}: `{json.dumps(json.loads(e.read_text()))}`"]
    for c in ctrl:
        L += [f"- {c['source']} {c['variant']} (exclusions {'yes' if c['exclusions'] else 'no'}): meshes {c['meshes']}, "
              f"rows {c['n_rows_main']}, dropped non-finite {c['rows_dropped_nonfinite']}, missing methods "
              f"{c['missing_methods']}" + (f", GT recomputed against the files {c['gt_recomputed']}" if 'gt_recomputed' in c else "")]
    L += ["", "## 4. Regola di decisione (decision rule; PLAN E6 + E4c-3): common support, unseen templates, FR, cal. d_F", ""]
    L += decision(sp, de, iv, rl, sources) + ["", "No multiplicity correction. Compact passes the prespecified criterion "
                                             "with a narrow margin (see the secondary analyses S1 and S3 below).", ""]
    L += ["### Secondarie post hoc S1 e S3 (post hoc secondary analyses, after the results, internal review; the official outcome stays E6)", ""]
    L += secondary(de, sources) + [""]
    pairs_md, inv_md = {}, {}
    for i, s in enumerate(sources):
        L += [f"## {5 + i}. {s}", ""]
        for g in ("fr", "sr"):
            L += [f"### Spearman con {g.upper()}, supporto common (Spearman with the GT, common support; declared reading; bootstrap over identities, 1,000 "
                  "replicates)", ""] + main_table(sp, de, s, g, "common") + [""]
        L += ["### Invariance (same identity in different templates), common support", ""]
        tab, per = inv_tables(iv, s, "common")
        L += tab + [""]
        L += ["### Secondaria: patch intera (secondary: whole patch of the template, `full`), FR", ""] + main_table(sp, de, s, "fr", "full") + [""]
        tabf, _ = inv_tables(iv, s, "full")
        L += ["Invarianza, patch intera:", ""] + tabf + [""]
        nw = pick(sp, source=s, variant="common", exclusions=True)
        nw = nw[nw.set.str.startswith("now_rows") & nw.declared]
        if len(nw):
            L += ["### NoW metrical sulle sue righe (metrical NoW on its rows, subset), with the other methods on the same rows", "",
                  nw.pivot_table(index="method", columns=["set", "gt"], values="rho").to_markdown(floatfmt=".3f"), ""]
        io = pick(sp, source=s, variant="common", exclusions=True, method="icp_ordered")
        if len(io):
            L += ["ICP on the ordered rows (like the benchmark): " + "; ".join(
                f"{r.set} {r.gt.upper()} {f3(r.rho, r.lo, r.hi)}" for r in io.itertuples()), ""]
        pm = []
        for g in ("fr", "sr"):
            for m in DECL[g]:
                pm += pair_matrix(sp, de, s, g, m)
        pairs_md[s], inv_md[s] = pm, per
        L += [f"Matrices per template pair (common support): `pairs_{s}{a.tag}.md` (Spearman and delta E2b), "
              f"`invariance_{s}{a.tag}.md` (rank-1, AUC, ratio).", ""]
    L += ["## Sensitivity analysis: without exclusions (common support, all transfers)", "",
          "| source | method | GT | cross, with exclusions | cross, without |", "|---|---|---|---|---|"]
    for s in sources:
        for g in ("fr", "sr"):
            for m in DECL[g]:
                q = pick(sp, source=s, gt=g, method=m, variant="common", set="cross")
                if len(q) == 2:
                    a1, a0 = q[q.exclusions].iloc[0], q[~q.exclusions].iloc[0]
                    L.append(f"| {s} | {LAB[m]} | {g.upper()} | {f3(a1.rho, a1.lo, a1.hi)} | {f3(a0.rho, a0.lo, a0.hi)} |")
    L += [""]
    fig = figure(iv, sources, a.tag)
    L += [f"![invariance rank-1, common support]({fig})", ""]
    let = K.OUT / "lettura.md"
    if let.exists() and not a.tag:
        L += let.read_text().split("\n")
    (K.OUT / f"results{a.tag}.md").write_text("\n".join(L) + "\n")
    for s in sources:
        (K.OUT / f"pairs_{s}{a.tag}.md").write_text("\n".join([f"# {s}: Spearman per template pair", ""] + pairs_md[s]))
        (K.OUT / f"invariance_{s}{a.tag}.md").write_text("\n".join([f"# {s}: invariance per ordered pair", ""] + inv_md[s]))
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()

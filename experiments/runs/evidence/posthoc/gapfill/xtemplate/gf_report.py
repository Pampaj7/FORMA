"""Report of gf_ct.py (step ``report``): rows of supp:tab:xtemplate_inv / _strict / _patch (in xtemplate/) and of
supp:tab:rankstab_xt (in rankstab_xt/), after the reproduction checks against the outputs of the paper and the values of
FORMA-Open printed in the draft. POST HOC / descriptive. Seed means: replicate by replicate (same per-subject
replicates), 95% percentile CI; for AUC and rank-1 (tables without CI) the mean of the points.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gf_ct import EV, LABEL, RXT, THIS, XD, labels, xd

SRC = ("hifi3d", "facescape", "faceverse")
DGC = [f"bbc_factorizeddgcnnpurenative_s{s}" for s in (1234, 2345, 3456)]
DGO, DGOWN = ["dgcnnopen_s1234", "dgcnnopen_s2345"], ["dgcnnopenown_s1234", "dgcnnopenown_s2345"]
# FORMA-Open printed in the draft: xtemplate_inv (AUC, rank-1 x 3 sources), strict (S1, S3 x HIFI3D, FaceScape:
# delta, lo, hi), patch (AUC, rank-1 x HIFI3D, FaceScape), rankstab_xt full patch (Spearman x 3)
PRINTED = {"inv": [0.999, 0.984, 0.983, 0.877, 1.000, 0.999],
           "strict": [-0.038, -0.048, -0.030, -0.051, -0.063, -0.040, -0.127, -0.150, -0.106, -0.159, -0.184, -0.138],
           "patch": [0.811, 0.221, 0.749, 0.231], "rs_full": [0.615, 0.630, 0.573]}
TOL = 1e-9


def cmp(A, B, on, nums) -> dict:
    J = A.merge(B, on=on, suffixes=("", "_p"))
    d = np.abs(J[nums].to_numpy(float) - J[[f"{n}_p" for n in nums]].to_numpy(float))
    return {"rows": len(J), "max_abs": float(np.nanmax(d)) if len(J) else np.nan}


def load(kind: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(THIS / "eval" / f"{v}_{s}" / f"{kind}.csv") for v in ("common", "full") for s in SRC])


def main() -> None:
    I, D = load("invariance"), load("deltas")
    R = {(v, s): np.load(THIS / "eval" / f"{v}_{s}" / "delta_replicas.npz") for v in ("common", "full") for s in SRC}
    PI, PD = pd.read_csv(EV / "cross_template/invariance.csv"), pd.read_csv(EV / "cross_template/deltas.csv")
    ki = ["source", "variant", "exclusions", "method", "query", "gallery"]
    kd = ["source", "variant", "exclusions", "method", "gt", "set", "vs"]
    rep = {"invariance_vs_paper": cmp(I, PI, ki, ["auc", "auc_lo", "auc_hi", "rank1", "rank1_lo", "rank1_hi"]),
           "deltas_vs_paper": cmp(D, PD, kd, ["delta", "lo", "hi"])}

    def inv(m, src, var, q):
        x = I[(I["source"] == src) & (I["variant"] == var) & (I["method"] == f"{m}|dF") & (I["query"] == q) &
              (I["gallery"] == "ALL")]
        if len(x) != 1:
            raise SystemExit(f"invariance {m} {src} {var} {q}: {len(x)}")
        return [float(x["auc"].iloc[0]), float(x["rank1"].iloc[0])]

    def dl(m, src, kind):
        x = R[("common", src)][f"{kind}|{m}"]
        return x

    # --- FORMA-Open against the draft
    got = {"inv": sum((inv("open", s, "common", "unseen:open") for s in SRC), []),
           "strict": sum(([float(dl("open", s, k)[0]), *xd.ci(dl("open", s, k))] for s in ("hifi3d", "facescape")
                          for k in ("S1", "S3")), []),
           "patch": sum((inv("open", s, "full", "ALL") for s in ("hifi3d", "facescape")), [])}
    RS = pd.read_csv(RXT / "rank_stability_full/summary_xtemplate.csv")

    def rsrow(m, src, var, met, S_=None):
        S_ = RS if S_ is None else S_
        x = S_[(S_["dominio"] == f"{src}/{var}") & (S_["sottoinsieme"] == "tutte") & (S_["riferimento"] == "ref_fixed") &
               (S_["metodo"] == m) & (S_["metrica"] == met)]
        if len(x) != 1:
            raise SystemExit(f"rs {m} {src} {var} {met}: {len(x)}")
        return x.iloc[0]

    got["rs_full"] = [float(rsrow("open|dF", s, "full", "spearman")["mediana"]) for s in SRC]
    rep["open_printed"] = {k: {"computed": [round(x, 3) for x in v], "printed": PRINTED[k],
                               "ok": [round(x, 3) for x in v] == PRINTED[k]} for k, v in got.items()}
    PS = pd.read_csv(EV / "rank_stability/summary_xtemplate.csv")
    ks = ["bench", "dominio", "sottoinsieme", "riferimento", "metodo", "metrica"]
    rep["rs_full_vs_paper"] = cmp(RS, PS, ks, ["mediana", "lo", "hi"])
    rep["rs_full_dgcnn_compact_vs_posthoc"] = [
        cmp(RS, pd.read_csv(EV / f"posthoc/dgcnn/rank_stability/s{s}/summary_xtemplate.csv"), ks, ["mediana", "lo", "hi"])
        for s in (1234, 2345, 3456)]
    has_now = bool(((RS["metodo"] == "now") & RS["dominio"].str.endswith("/full")).any())   # NoW on the full patch: only if computed
    bad = [k for k in ("invariance_vs_paper", "deltas_vs_paper", "rs_full_vs_paper") if not rep[k]["max_abs"] <= TOL] + \
        [k for k, v in rep["open_printed"].items() if not v["ok"]] + \
        [i for i, x in enumerate(rep["rs_full_dgcnn_compact_vs_posthoc"]) if not x["max_abs"] <= TOL] + \
        []
    rep["ok"] = not bad
    if bad:
        (THIS / "results.json").write_text(json.dumps({"reproduction": rep}, indent=1, default=float) + "\n")
        raise SystemExit(f"reproduction failed: {bad}")

    # --- xtemplate_inv, strict, patch
    out = {"label": LABEL, "reproduction": rep, "seen_compact": sorted(xd.SEEN_COMPACT),
           "seen_open": ["flame2023", "gnm", "ict"], "rows": {}}
    rows = out["rows"]
    f3 = lambda xs: " & ".join(f"{x:.3f}" for x in xs)  # noqa: E731
    pdf = lambda x: f"\\pd{{{x[0]:+.3f}}}{{{x[1]:+.3f}}}{{{x[2]:+.3f}}}"  # noqa: E731

    def mean_inv(ms, var, q):
        return list(np.mean([sum((inv(m, s, var, q(m)) for s in SRC), []) for m in ms], axis=0))

    rows["inv"] = {"FORMA-DGCNN (mean 3)": mean_inv(DGC, "common", lambda m: f"unseen:{m}"),
                   **{f"{m} (Compact pairs)": mean_inv([m], "common", lambda m: f"unseen:{m}") for m in DGO},
                   **{f"{m} (unseen by Open)": mean_inv([m], "common", lambda m: f"unseen:{m}") for m in DGOWN}}

    def strict(ms, src):
        o = []
        for k in ("S1", "S3"):
            x = np.mean([dl(m, src, k) for m in ms], axis=0)
            o.append([float(x[0]), *xd.ci(x)])
        return o

    rows["strict"] = {src: {"FORMA-DGCNN (mean 3)": strict(DGC, src),
                            **{f"{m} (Compact pairs)": strict([m], src) for m in DGO},
                            **{f"{m} (unseen by Open)": strict([m], src) for m in DGOWN}} for src in SRC}
    rows["patch"] = {"FORMA-DGCNN (mean 3)": list(np.mean([sum((inv(m, s, "full", "ALL") for s in ("hifi3d", "facescape")), [])
                                                           for m in DGC], axis=0)),
                     **{m: sum((inv(m, s, "full", "ALL") for s in ("hifi3d", "facescape")), []) for m in DGO}}
    (THIS / "results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    ind = "FORMA-DGCNN$^{\\mathrm{ind}}$"
    (THIS / "rows_inv.tex").write_text("\n".join([
        f"{ind} & {f3(rows['inv']['FORMA-DGCNN (mean 3)'])} \\\\",
        f"FORMA-DGCNN-Open$^\\ast$ & {f3(rows['inv']['dgcnnopen_s1234 (Compact pairs)'])} \\\\",
        f"FORMA-DGCNN-Open & {f3(rows['inv']['dgcnnopenown_s1234 (unseen by Open)'])} \\\\"]) + "\n")
    L = []
    for src in ("hifi3d", "facescape"):
        r = rows["strict"][src]
        L += [f"{ind} & {pdf(r['FORMA-DGCNN (mean 3)'][0])} & {pdf(r['FORMA-DGCNN (mean 3)'][1])} \\\\",
              f"FORMA-DGCNN-Open$^\\ast$ & {pdf(r['dgcnnopen_s1234 (Compact pairs)'][0])} & "
              f"{pdf(r['dgcnnopen_s1234 (Compact pairs)'][1])} \\\\",
              f"FORMA-DGCNN-Open & {pdf(r['dgcnnopenown_s1234 (unseen by Open)'][0])} & "
              f"{pdf(r['dgcnnopenown_s1234 (unseen by Open)'][1])} \\\\", ""]
    (THIS / "rows_strict.tex").write_text("\n".join(L))
    (THIS / "rows_patch.tex").write_text("\n".join([
        f"{ind} & {f3(rows['patch']['FORMA-DGCNN (mean 3)'])} \\\\",
        f"FORMA-DGCNN-Open & {f3(rows['patch']['dgcnnopen_s1234'])} \\\\"]) + "\n")
    s2 = {k: rows["inv"][k] for k in ("dgcnnopen_s2345 (Compact pairs)", "dgcnnopenown_s2345 (unseen by Open)")}
    st2 = {src: {k: rows["strict"][src][k] for k in ("dgcnnopen_s2345 (Compact pairs)", "dgcnnopenown_s2345 (unseen by Open)")}
           for src in ("hifi3d", "facescape")}
    cap = [
        "# Captions (1 sentence each) and colored columns", "",
        "None of the three tables has columns colored by rank.", "",
        "## supp:tab:xtemplate_inv",
        "$^{\\mathrm{ind}}$Compact recipe with a DGCNN encoder, mean of three seeds; FORMA-DGCNN-Open is seed 1 "
        "($^\\ast$: pairs unseen by FORMA-Compact s1; unmarked: pairs unseen by the Open recipe), seed 2 gives AUC/rank-1 "
        + "; ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(s2['dgcnnopen_s2345 (Compact pairs)'][0::2],
                                                         s2['dgcnnopen_s2345 (Compact pairs)'][1::2]))
        + " ($^\\ast$) and " + "; ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(s2['dgcnnopenown_s2345 (unseen by Open)'][0::2],
                                                                           s2['dgcnnopenown_s2345 (unseen by Open)'][1::2]))
        + " on HIFI3D, FaceScape and FaceVerse.", "",
        "## supp:tab:xtemplate_strict (rows: HIFI3D block, then FaceScape block)",
        "$^{\\mathrm{ind}}$Compact recipe with a DGCNN encoder, mean of three seeds with the interval of the mean; "
        "FORMA-DGCNN-Open is seed 1 ($^\\ast$: S1 on the pairs of FORMA-Compact s1), seed 2 gives S1 "
        + ", ".join(f"{st2[s]['dgcnnopen_s2345 (Compact pairs)'][0][0]:+.3f} ($^\\ast$) / "
                    f"{st2[s]['dgcnnopenown_s2345 (unseen by Open)'][0][0]:+.3f}" for s in ("hifi3d", "facescape"))
        + " and S3 " + ", ".join(f"{st2[s]['dgcnnopen_s2345 (Compact pairs)'][1][0]:+.3f}" for s in ("hifi3d", "facescape"))
        + " on HIFI3D and FaceScape.", "",
        "## supp:tab:xtemplate_patch",
        "$^{\\mathrm{ind}}$Compact recipe with a DGCNN encoder, mean of three seeds; FORMA-DGCNN-Open is seed 1, seed 2 "
        "gives AUC/rank-1 " + "; ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(rows['patch']['dgcnnopen_s2345'][0::2],
                                                                          rows['patch']['dgcnnopen_s2345'][1::2]))
        + " on HIFI3D and FaceScape (all template pairs, so the Compact-pairs and Open-unseen readings coincide).", ""]
    (THIS / "caption.md").write_text("\n".join(cap).replace(" -0.", " $-$0."))

    # --- rankstab_xt: common region (posthoc/xdisc_dgcnn) and full patch (here), mean replicate by replicate
    PIc = np.load(XD / "rank_stability_xtemplate/per_identity_xtemplate.npz")
    PIf = np.load(RXT / "rank_stability_full/per_identity_xtemplate.npz")
    Sc = pd.read_csv(XD / "rank_stability_xtemplate/summary_xtemplate.csv")
    import rs

    def cell(ms, src, var, met):
        P_, S_ = (PIc, Sc) if var == "common" else (PIf, RS)
        reps = []
        for m in ms:
            key = f"{src}|{var}|ref_fixed|tutte::{m}"
            x = xd.rep_medians(P_[key][:, rs.METRICS.index(met)], rs.counts(len(P_[key])))
            r = rsrow(m, src, var, met, S_)
            if abs(x[0] - r["mediana"]) > 1e-12 or max(abs(a - b) for a, b in zip(xd.ci(x), (r["lo"], r["hi"]))) > 1e-12:
                raise SystemExit(f"replicates different from the summary: {key} {met}")
            reps.append(x)
        x = np.mean(reps, axis=0)
        return [float(x[0]), *xd.ci(x)]

    rxt = {"label": LABEL, "reproduction": {k: rep[k] for k in ("rs_full_vs_paper", "rs_full_dgcnn_compact_vs_posthoc")} |
           {"open_printed_full_spearman": rep["open_printed"]["rs_full"]}, "rows": {}}
    groups = {"FORMA-DGCNN (mean 3)": [f"{m}|dF" for m in DGC], "FORMA-DGCNN-Open (2 seeds)": [f"{m}|dF" for m in DGO],
              **{f"{m} (seed)": [f"{m}|dF"] for m in DGO}}
    for g, ms in groups.items():
        rxt["rows"][g] = {met: {f"{var}|{s}": cell(ms, s, var, met) for var in ("common", "full") for s in SRC}
                          for met in ("spearman", "overlap10")}
    if has_now:
        rxt["rows"]["NoW metrical (full patch)"] = {met: {f"full|{s}": [float(rsrow("now", s, "full", met)[k])
                                                                        for k in ("mediana", "lo", "hi")] for s in SRC}
                                                    for met in ("spearman", "overlap10")}
        nowc = {met: {s: [float(rsrow("now", s, "common", met, PS)[k]) for k in ("mediana", "lo", "hi")] for s in SRC}
                for met in ("spearman", "overlap10")}
    (RXT / "results.json").write_text(json.dumps(rxt, indent=1, default=float) + "\n")
    ci_ = lambda x: f"\\ci{{{x[0]:.3f}}}{{{x[1]:.3f}}}{{{x[2]:.3f}}}"  # noqa: E731
    L = []
    for met in ("spearman", "overlap10"):
        for g, name in (("FORMA-DGCNN (mean 3)", ind), ("FORMA-DGCNN-Open (2 seeds)", "FORMA-DGCNN-Open (2 seeds)")):
            r = rxt["rows"][g][met]
            L.append(f"{name} & " + " & ".join(ci_(r[f"{v}|{s}"]) for v in ("common", "full") for s in SRC) + " \\\\")
        if has_now:
            r = rxt["rows"]["NoW metrical (full patch)"][met]
            L.append("NoW metrical$^\\S$ & " + " & ".join(ci_(nowc[met][s]) for s in SRC) + " & " +
                     " & ".join(ci_(r[f"full|{s}"]) for s in SRC) + " \\\\")
        L.append("")
    (RXT / "rows.tex").write_text("\n".join(L))
    (RXT / "caption.md").write_text(
        "# Caption (1 sentence) and colored columns\n\nRows: Spearman block (DGCNN, DGCNN-Open"
        + (", NoW metrical replacing the existing row" if has_now else "") + "), then overlap@10 block. No column colored by rank.\n\n"
        "$^{\\mathrm{ind}}$Compact recipe with a DGCNN encoder, mean of three seeds; (2 seeds): mean of seeds 1 and 2, "
        "intervals of the mean" + ("; NoW metrical on the full patch uses the oracle landmarks projected onto each mesh, as in "
        "the common region" if has_now else "") + ".\n")
    print(json.dumps(rep, indent=1, default=float))

#!/usr/bin/env python3
"""LaTeX tables of the cross-template benchmark (supplementary), from the CSVs of ``ct_eval.py``: ``supp:tab:xtemplate``
(common support, main), ``supp:tab:xtemplate_strict`` (secondary analyses S1 and S3) and ``supp:tab:xtemplate_patch``
(whole patch, invariance).

    python3 experiments/cross_template/ct_tex.py        (standard library only: runs on the frontend)

Output: ``figures/snippets/cross_template.tex``. Numbers copied from the CSVs with 3 decimals (like ``results.md``), "--" where
the value does not exist. results.md labels from ``LAB`` of ``ct_report.py`` (read with ast, without importing it: it wants
numpy and pandas). At the end it rereads ``results.md`` and checks, cell by cell, that every number written matches
that of the report; the numbers that results.md does not report (same-transferred on the unseen ones, invariance of ICP/NICP/NoW on the
blocks of Compact s1234) go through consistency checks on the CSVs: cross - same = delta of ``deltas.csv``, AUC of
ICP/NICP = AUC of Compact - ``relative.csv``.
"""

from __future__ import annotations

import ast
import csv
import re
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
EV = REPO / "experiments/runs/evidence/cross_template"
OUT = REPO / "figures/snippets/cross_template.tex"
SRC = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse"}
MD_SRC = {"## 5. hifi3d": "hifi3d", "## 6. facescape": "facescape", "## 7. faceverse": "faceverse"}
MD_TAB = {"### Spearman with FR, common support": "fr", "### Invariance (same identity in different templates), common support": "inv",
          "### Secondaria: patch intera": "patch_fr", "Invarianza, patch intera:": "patch_inv", "### NoW metrical sulle sue righe": "now",
          "## 4. Regola di decisione": "e6", "### Secondarie post hoc S1 e S3": "s13"}
COMMON = ("common", "True")             # main variant, with the E4c exclusions (like results.md)
BASE = "compact_s1234"                  # rows of ICP/NICP/NoW: the templates not seen by Compact s1234 (like results.md)


def lab_from_ct_report() -> dict:
    tree = ast.parse((THIS / "ct_report.py").read_text())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "LAB"]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "ct_report.py", "exec"), ns)
    return ns["LAB"]


def read_csv(name: str) -> list[dict]:
    with open(EV / name, newline="") as f:
        r = csv.DictReader(f)
        return [dict(row, _line=r.line_num) for row in r]


def num(s: str):
    return float(s) if s not in ("", "nan") else None


def u3(x) -> str:
    return "--" if x is None else f"{x:.3f}"


def pd3(x, lo, hi) -> str:
    return rf"\pd{{{x:+.3f}}}{{{lo:+.3f}}}{{{hi:+.3f}}}"


def spans(lines) -> str:
    """[2, 3, 4, 9] -> '2-4,9'."""
    out, ls = [], sorted(set(lines))
    for n in ls:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


class Tables:
    # (LaTeX label, method in the CSVs, encoder of the unseen templates)
    ENCODERS = [("FORMA-Compact, s1", "compact_s1234|dF", "compact_s1234"), ("FORMA-Compact, s2", "compact_s2345|dF", "compact_s2345"),
                ("FORMA-Full$^{\\mathrm{in}}$", "full|dF", "full"), ("FORMA-Open", "open|dF", "open")]
    BASELINES = [("Rigid ICP, mm$^\\ast$", "icp", BASE), ("NICP to a template, mm$^\\ast$", "nicp_template", BASE),
                 ("NoW metrical$^\\S$", "now", BASE)]

    def __init__(self):
        self.lab = lab_from_ct_report()
        self.sp = {(r["source"], r["variant"], r["exclusions"], r["method"], r["gt"], r["set"]): r for r in read_csv("spearman.csv")}
        self.de = {(r["source"], r["variant"], r["exclusions"], r["method"], r["gt"], r["set"], r["vs"]): r for r in read_csv("deltas.csv")}
        self.inv = {(r["source"], r["variant"], r["exclusions"], r["method"], r["query"], r["gallery"]): r for r in read_csv("invariance.csv")}
        self.rel = {(r["source"], r["variant"], r["exclusions"], r["method"], r["vs"]): r for r in read_csv("relative.csv")}
        self.lines: list = []               # (file, row) of the CSVs used by the LaTeX row under construction
        self.checks: list = []              # (LaTeX text, ref. results.md (src, tab, key, cell) or None)
        self.csv_checks = 0                 # numbers checked only with the consistency between CSVs
        self.csv_only = 0                   # numbers without independent check (rank-1 of ICP/NICP/NoW on the unseen ones)

    def get(self, table, name, key):
        r = table[key]
        self.lines.append((name, r["_line"]))
        return r

    # ---- cells: (LaTeX text, reference in results.md or None)
    def fr_cells(self, s, meth, unseen) -> list:
        lab = self.lab[meth]
        if meth == "now":           # NoW: only its cross rows (all), no same-transferred nor delta
            r = self.get(self.sp, "spearman.csv", (s, *COMMON, "now", "fr", "now_rows:cross"))
            return [("--", None), (u3(num(r["rho"])), ((s, "now", "now"), 1)), ("--", None)]
        cross = self.get(self.sp, "spearman.csv", (s, *COMMON, meth, "fr", f"cross_unseen:{unseen}"))
        same = self.get(self.sp, "spearman.csv", (s, *COMMON, meth, "fr", f"same_transfer_unseen:{unseen}"))
        d = self.get(self.de, "deltas.csv", (s, *COMMON, meth, "fr", f"cross_unseen:{unseen}", f"same_transfer_unseen:{unseen}"))
        # same-transferred on the unseen ones: results.md does not report it, cross - same must give the delta of deltas.csv
        assert abs(num(cross["rho"]) - num(same["rho"]) - num(d["delta"])) < 1e-9, (s, meth)
        self.csv_checks += 1
        return [(u3(num(same["rho"])), None), (u3(num(cross["rho"])), ((s, "fr", lab), 6)),
                (pd3(num(d["delta"]), num(d["lo"]), num(d["hi"])), ((s, "fr", lab), 7))]

    def inv_cells(self, s, meth, query, variant="common") -> list:
        r = self.get(self.inv, "invariance.csv", (s, variant, "True", meth, query, "ALL"))
        auc, r1 = num(r["auc"]), num(r["rank1"])
        tab = "inv" if variant == "common" else "patch_inv"
        if query == "ALL" or meth not in ("icp", "nicp_template", "now"):
            return [(u3(auc), ((s, tab, (self.lab[meth], query)), 4)), (u3(r1), ((s, tab, (self.lab[meth], query)), 5))]
        # ICP/NICP/NoW on the blocks of Compact s1234: results.md reports only the AUC of ICP (E6 table)
        out = [(u3(auc), ((None, "e6", (self.lab["compact_s1234|dF"], s)), 5) if meth == "icp" else None), (u3(r1), None)]
        if meth != "now":
            enc = self.inv[(s, variant, "True", "compact_s1234|dF", query, "ALL")]
            rel = self.rel[(s, variant, "True", "compact_s1234|dF", f"{meth} ({query})")]
            assert abs(num(enc["auc"]) - num(rel["delta_auc"]) - auc) < 1e-9, (s, meth)
            self.csv_checks += 1
        self.csv_only += 1 + (meth == "now")
        return out

    def row(self, label, cells) -> str:
        line = f"{label} & " + " & ".join(t for t, _ in cells) + r" \\"
        src = "  % " + "; ".join(f"{f}:{spans(n for g, n in self.lines if g == f)}" for f in
                                 dict.fromkeys(f for f, _ in self.lines)) if self.lines else ""
        self.lines = []
        self.checks += [(t, ref) for t, ref in cells]
        return line + src

    # ---- supp:tab:xtemplate (FR) and supp:tab:xtemplate_inv (invariance), same rows
    def main(self) -> tuple[list[str], list[str]]:
        fr, inv = [], []
        for item in self.ENCODERS + [None] + self.BASELINES:
            if item is None:
                fr.append(r"\midrule")
                inv.append(r"\midrule")
                continue
            lab, meth, unseen = item
            fr.append(self.row(lab, [c for s in SRC for c in self.fr_cells(s, meth, unseen)]))
            # NoW: invariance on the blocks of Compact s1234, like ICP and NICP
            inv.append(self.row(lab.replace("$^\\S$", "$^{\\S\\ast}$"), [c for s in SRC for c in self.inv_cells(s, meth, f"unseen:{unseen}")]))
        return fr, inv

    # ---- supp:tab:xtemplate_strict: S1 (cross with both sides transferred) and S3 (templates not seen by any encoder)
    def strict(self) -> list[str]:
        L = []
        for s in ("hifi3d", "facescape"):
            L += ([r"\midrule"] if L else []) + [rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{SRC[s]}}}}} \\"]
            for lab, meth, unseen in self.ENCODERS:
                cells = []
                for (st, vs), j in (((f"cross_unseen_transf:{unseen}", f"same_transfer_unseen:{unseen}"), 3), (("S3_cross", "S3_same_transfer"), 4)):
                    d = self.get(self.de, "deltas.csv", (s, *COMMON, meth, "fr", st, vs))
                    cells.append((pd3(num(d["delta"]), num(d["lo"]), num(d["hi"])), ((None, "s13", (self.lab[meth], s)), j)))
                L.append(self.row(lab, cells))
        return L

    # ---- supp:tab:xtemplate_patch: whole patch, invariance on all blocks
    def patch(self) -> list[str]:
        return [self.row(lab.replace("$^\\ast$", ""), [c for s in ("hifi3d", "facescape") for c in self.inv_cells(s, meth, "ALL", "full")])
                for lab, meth, _ in self.ENCODERS + self.BASELINES[:1]]

    # ---- check against results.md
    def verify(self, md_path: Path) -> int:
        md, src, tab, starts = {}, None, None, {}
        for i, line in enumerate(md_path.read_text().splitlines(), 1):
            if line.startswith("## "):
                src = MD_SRC.get(line.strip())
                tab = None
            hit = next((v for k, v in MD_TAB.items() if line.startswith(k)), None)
            if hit:
                tab = hit
                starts[(src, tab)] = i
            elif line.startswith("#"):
                tab = None
            if tab and line.startswith("| ") and not line.startswith(("| metodo", "| encoder", "| method", "|---", "|:--")):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                key = (cells[0], cells[1]) if tab in ("inv", "patch_inv", "e6", "s13") else cells[0]
                md[(src, tab, key)] = cells
        self.md_starts = starts
        pat = re.compile(r"[+-]?\d\.\d{3}")
        n = 0
        for t, ref in self.checks:
            got = pat.findall(t)
            if ref is None:
                continue
            (s, tb, key), j = ref
            want = pat.findall(md[(s, tb, key)][j])
            assert got and got == want[:len(got)], f"{key} [{s} {tb} cell {j}]: LaTeX {got} != results.md {want}"
            n += len(got)
        return n


def main() -> None:
    T = Tables()
    (fr, inv), strict, patch = T.main(), T.strict(), T.patch()
    n = T.verify(EV / "results.md")
    tot = sum(len(re.findall(r"[+-]?\d\.\d{3}", t)) for t, _ in T.checks)
    st = T.md_starts
    hdr3 = " & ".join(rf"\multicolumn{{3}}{{c}}{{{v}}}" for v in SRC.values())
    cmid3 = "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(3))
    hdr2 = " & ".join(rf"\multicolumn{{2}}{{c}}{{{v}}}" for v in SRC.values())
    cmid2 = "".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(3))
    IN = r"$^{\mathrm{in}}$In-domain: generators of all three sources seen in training."
    L = [
        "% Benchmark cross-template: supp:tab:xtemplate (FR), supp:tab:xtemplate_inv, supp:tab:xtemplate_strict, supp:tab:xtemplate_patch.",
        "% GENERATED by experiments/cross_template/ct_tex.py: do not edit by hand, regenerate.",
        "% Sources (experiments/runs/evidence/cross_template/, produced by experiments/cross_template/ct_eval.py; common variant, E4c exclusions):",
        "%   xtemplate, same:   spearman.csv (fr, same_transfer_unseen:<enc>; not in results.md, check cross - same = delta)",
        f"%   xtemplate, cross:  spearman.csv (fr, cross_unseen:<enc>); results.md:{st[('hifi3d', 'fr')]},{st[('facescape', 'fr')]},{st[('faceverse', 'fr')]}",
        "%   xtemplate, Delta:  deltas.csv (cross_unseen:<enc> vs same_transfer_unseen:<enc>); same rows as results.md",
        f"%   xtemplate, inv.:   invariance.csv (query 'unseen:<enc>', gallery ALL); results.md:{st[('hifi3d', 'inv')]},{st[('facescape', 'inv')]},{st[('faceverse', 'inv')]}",
        f"%                      ICP/NICP/NoW on the blocks of Compact s1234: AUC of ICP in results.md:{st[(None, 'e6')]} (E6), AUC of NICP from relative.csv",
        f"%   NoW, cross:        spearman.csv (now_rows:cross); results.md:{st[('hifi3d', 'now')]},{st[('facescape', 'now')]},{st[('faceverse', 'now')]}",
        f"%   strict (S1, S3):   deltas.csv (cross_unseen_transf:<enc>; S3_cross vs S3_same_transfer); results.md:{st[(None, 's13')]}",
        f"%   whole patch:       invariance.csv (variant full, query ALL); results.md:{st[('hifi3d', 'patch_inv')]},{st[('facescape', 'patch_inv')]}",
        "%   The exact rows of the CSVs are in a comment at the end of every row of the table.",
        f"% Check: {n} numbers out of {tot} equal to results.md cell by cell; {T.csv_checks} consistency checks between CSVs;",
        f"%   {T.csv_only} numbers without independent confirmation (rank-1 of ICP/NICP/NoW on the blocks of Compact s1234, AUC of NoW).",
        "",
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \scriptsize",
        r"  \caption{TODO-writer}",
        r"  \label{supp:tab:xtemplate}",
        r"  \setlength{\tabcolsep}{2pt}",
        r"  \begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}l" + "ccc" * 3 + "@{}}",
        r"\toprule",
        f" & {hdr3} \\\\",
        cmid3,
        "Distance" + " & same & cross & $\\Delta$ [95\\% CI]" * 3 + r" \\",
        r"\midrule",
        *fr,
        r"\bottomrule",
        r"\end{tabular}",
        r"  \end{adjustbox}",
        r"  \par\smallskip{\footnotesize\raggedright "
        r"Same and cross: connectivities unseen by the model in training; same-template pairs have both sides transferred. "
        r"$\Delta$: paired 95\% interval. " + IN + r" $^\ast$Pairs of FORMA-Compact s1 (its unseen connectivities). "
        r"$^\S$Oracle landmarks (projected from the original mesh); FR over all its cross-template pairs, no same-template set.\par}",
        r"\end{table*}",
        "",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \scriptsize",
        r"  \caption{TODO-writer}",
        r"  \label{supp:tab:xtemplate_inv}",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{adjustbox}{max width=\linewidth}",
        r"\begin{tabular}{@{}l" + "cc" * 3 + "@{}}",
        r"\toprule",
        f" & {hdr2} \\\\",
        cmid2,
        "Distance" + " & AUC & rank-1" * 3 + r" \\",
        r"\midrule",
        *inv,
        r"\bottomrule",
        r"\end{tabular}",
        r"  \end{adjustbox}",
        r"  \par\smallskip{\footnotesize\raggedright "
        r"Template pairs unseen by the model in training. " + IN + r" $^\ast$Template pairs unseen by FORMA-Compact s1. "
        r"$^\S$Oracle landmarks (projected from the original mesh).\par}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \scriptsize",
        r"  \caption{TODO-writer}",
        r"  \label{supp:tab:xtemplate_strict}",
        r"  \setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"Distance & S1: both transferred & S3: unseen by all \\",
        r"\midrule",
        *strict,
        r"\bottomrule",
        r"\end{tabular}",
        r"  \par\smallskip{\footnotesize\raggedright " + IN + r"\par}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \scriptsize",
        r"  \caption{TODO-writer}",
        r"  \label{supp:tab:xtemplate_patch}",
        r"  \setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{HIFI3D} & \multicolumn{2}{c}{FaceScape} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Distance & AUC & rank-1 & AUC & rank-1 \\",
        r"\midrule",
        *patch,
        r"\bottomrule",
        r"\end{tabular}",
        r"  \par\smallskip{\footnotesize\raggedright " + IN + r"\par}",
        r"\end{table}",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L))
    print(f"[ct-tex] {OUT}: {n}/{tot} numbers equal to results.md; {T.csv_checks} checks between CSVs; "
          f"{T.csv_only} without independent confirmation")


if __name__ == "__main__":
    main()

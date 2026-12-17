#!/usr/bin/env python3
"""supp:tab:famos_zs (POST HOC, descriptive): rows of FORMA-DGCNN-Open seed 1 and seed 2 in the two blocks (d_F with c = 1
and with the calibrated c of the run, against d_P), columns rank-1, mAP, EER, AUC with size kept and removed, same bootstrap
per subject (``ei.N_BOOT`` replicates, seed ``ei.BOOT_SEED``). No new embedding: FaMoS latents of
``point_variants/dgcnn/open_famos_id.py embed`` (``dgcnn_open/famos_id``), distances of the other models already on disk.

    experiments/run.sh -u experiments/runs/evidence/posthoc/supp_fill/S46_famos_zs/fzs.py      (fzs.sbatch; CPU only)

Before the new numbers (it stops at any difference): (1) all the rows already in the table (16 rows, two blocks) redone
with the code of ``size_forma.evaluate`` and compared with the cells of the paper at 3 decimals; (2) the latents of DGCNN-Open
are of the same 150 scans (names = ``ei.items('eval')``, the same as the distances of the other models), with the
gallery check passed (input preparation of the checkpoint, not the quarantined one) and the sha256 of the
checkpoint of ``calib_e230.json``; (3) DGCNN-Open redone equal to ``dgcnn_open/famos_id/size_s1234_s2345.csv``;
(4) rank-1 and AUC with size of DGCNN-Open s1 (calibrated c) equal to the row of tab:famos_size. Outputs here.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO / "experiments/famos_domain"), str(REPO / "experiments/point_variants/dgcnn")]
import fd  # noqa: E402
import ei  # noqa: E402
import size_forma as sf  # noqa: E402
import open_famos_id as ofi  # noqa: E402
import ava_embed as ae  # noqa: E402

PAPER = REPO / "paper/main_paper_20261118.tex"
OPEN = {f"dgcnnopen_s{s}": s for s in (1234, 2345)}
METS = ("rank1", "mAP", "EER", "AUC")                   # order of the columns of the table
# rows of the table in the paper -> model of size_forma
PAPER_ROWS = {r"\ours{FORMA-Compact} s1": "factorized_s1234", r"\ours{FORMA-Compact} s2": "factorized_s2345",
              r"\ours{FORMA-Full}$^{\mathrm{in}}$": "massive_main", r"\ours{FORMA-Open}": "massive_open",
              r"\ours{FORMA-DGCNN} s1": "dgcnn_s1234", r"\ours{FORMA-DGCNN} s2": "dgcnn_s2345",
              r"\ours{FORMA-DGCNN} s3": "dgcnn_s3456", r"\quad DGCNN mean": sf.DG_MEAN}
NEW_ROWS = {r"\ours{FORMA-DGCNN-Open} s1": "dgcnnopen_s1234", r"\ours{FORMA-DGCNN-Open} s2": "dgcnnopen_s2345"}
BLOCKS = (("form", "c=1"), ("form_cal", "c cal."))


def paper_blocks() -> list[dict]:
    """Per block (c = 1, calibrated c): {label: [8 cells \\ci]} without colours or bold (read only)."""
    src = PAPER.read_text()
    k = src.index(r"\label{supp:tab:famos_zs}")
    body = src[k:src.index(r"\end{tabular}", k)]
    out = []
    for blk in body.split(r"\midrule")[1:]:
        rows = {}
        for line in blk.splitlines():
            line = re.sub(r"\\cellcolor\{[^}]*\}", "", line).replace(r"\textbf", "")
            cells = re.findall(r"\\ci\{\{?([^{}]*)\}?\}\{([^{}]*)\}\{([^{}]*)\}", line)
            if len(cells) == 8:
                rows[line.split("&")[0].strip()] = [r"\ci{%s}{%s}{%s}" % c for c in cells]
        out.append(rows)
    return out


def cells(R: dict, m: str, rd: str) -> list[str]:
    """The 8 cells of a row, as ``size_forma.tex`` (sline): per metric, size kept and removed."""
    out = []
    for met in METS:
        for key in (f"{m}|{rd}", f"{m}|shape"):
            lo, hi, _ = fd.ci(R[key, met])
            out.append(rf"\ci{{{sf._f(R[key, met][0])}}}{{{sf._f(lo)}}}{{{sf._f(hi)}}}")
    return out


def main() -> None:
    import famos_eval as fe
    sys.path.insert(0, str(REPO / "v3_work/trainer/tools"))
    import fact_paired as fp
    t0 = time.time()
    it = ei.items("eval")
    names = [p.stem for _, _, p in it]
    n = len(it)
    iu, ju = ei.pairs(n)
    # distances already on disk (as size_forma.evaluate: keys of ei.load_columns, names and pairs checked)
    ei.CKPT = {**ei.CKPT, **{m: None for m in sf.MODELS}}
    ei.COLUMNS = [(f"{m}|{r}", f"{m}|{r}", "", False) for m in sf.MODELS for r in ("form", "form_cal", "shape")]
    cols, _, failed = ei.load_columns("eval")
    chk = {"embed": {}, "c": {}}
    for m, s in OPEN.items():                                      # as open_famos_id.evaluate
        cal = json.loads(ae.calib_path(s, True).read_text())
        e = json.loads((ofi.OUT / f"embed_{m}.json").read_text())
        with np.load(ofi.OUT / f"{m}.npz") as z:
            same = list(z["names"].astype(str)) == names
            Z = np.asarray(z["Z"], np.float64)
        chk["embed"][m] = {"names_equal_eval_items": same, "n": len(Z), "gallery_ok": e["ok"],
                           "gallery_max_abs": e["Z_galleria_famos_vs_matrice"]["max_abs"], "tol_Z": e["tol_Z"],
                           "sha256_equal_calib": e["checkpoint_sha256"] == cal["sha256_checkpoint"],
                           "checkpoint_equal_calib": Path(e["checkpoint"]).resolve() == Path(cal["checkpoint"]).resolve()}
        if not (same and e["ok"] and chk["embed"][m]["sha256_equal_calib"] and chk["embed"][m]["checkpoint_equal_calib"]):
            raise SystemExit(f"{m}: invalid latents {chk['embed'][m]}")
        d = fp.distances(Z, iu, ju, Path(cal["checkpoint"]), (cal["c_median"], cal["c_ls"]))
        for k in ("form", "form_cal", "shape"):
            failed[f"{m}|{k}"] = int((~np.isfinite(d[k])).sum())
            cols[f"{m}|{k}"] = np.where(np.isfinite(d[k]), d[k], np.inf)
        chk["c"][m] = cal["c_median"]
    subj_names = sorted({x for x, _, _ in it})
    subj = np.asarray([subj_names.index(x) for x, _, _ in it])
    ns = len(subj_names)
    gen = subj[iu] == subj[ju]
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    W = np.where(gen[None], counts[:, subj[iu]], counts[:, subj[iu]] * counts[:, subj[ju]]).astype(np.float64)
    wq = counts[:, subj].astype(np.float64)
    R = {}
    for key in cols:                                               # as size_forma.evaluate
        D = np.zeros((n, n))
        D[iu, ju] = D[ju, iu] = cols[key]
        r1, ap = ei.retrieval(D, subj)
        R[key, "rank1"] = fd.wmean(r1, wq)
        R[key, "mAP"] = fd.wmean(ap, wq)
        R[key, "AUC"] = np.asarray([fe.weighted_auc(-cols[key], gen, w) for w in W])
        R[key, "EER"] = np.asarray([ei.eer(cols[key], gen, w) for w in W])
    for r in ("form", "form_cal", "shape"):                       # mean of the 3 seeds, replicate by replicate
        for met in ei.METRICS:
            R[f"{sf.DG_MEAN}|{r}", met] = np.mean([R[f"{m}|{r}", met] for m in sf.DG], axis=0)
    bad = []
    # (1) existing rows against the paper, 3 decimals
    pb = paper_blocks()
    chk["paper"] = {}
    for (rd, tag), rows in zip(BLOCKS, pb):
        for lab, m in PAPER_ROWS.items():
            got, want = cells(R, m, rd), rows.get(lab)
            chk["paper"][f"{tag} {lab}"] = got == want
            if got != want:
                bad.append(f"{tag} {lab}: {got} against the paper {want}")
    # (3) DGCNN-Open against size_s1234_s2345.csv (with, without and CI; all the metrics, both readings)
    with open(ofi.OUT / "size_s1234_s2345.csv", newline="") as fh:
        ref = [r for r in csv.DictReader(fh) if r["modello"] in OPEN]
    dmax = 0.0
    for r in ref:
        km, kn, met = r["with_size"], r["without_size"], r["metrica"]
        got = (R[km, met][0], *fd.ci(R[km, met])[:2], R[kn, met][0], *fd.ci(R[kn, met])[:2])
        want = tuple(float(r[k]) for k in ("con", "with_lo", "with_hi", "senza", "without_lo", "without_hi"))  # csv columns, kept as they are: con is with size, senza is without size
        dmax = max(dmax, max(abs(a - b) for a, b in zip(got, want)))
    chk["open_vs_size_csv"] = {"n_rows": len(ref), "max_abs": dmax}
    if len(ref) != 16 or dmax > 1e-12:
        bad.append(f"DGCNN-Open against size_s1234_s2345.csv: {chk['open_vs_size_csv']}")
    # (4) rank-1 / AUC with size of DGCNN-Open s1 (calibrated c) against tab:famos_size (0.920 / 0.895)
    fs = (sf._f(R["dgcnnopen_s1234|form_cal", "rank1"][0]), sf._f(R["dgcnnopen_s1234|form_cal", "AUC"][0]))
    chk["famos_size_dgcnn_open_s1"] = {"rank1": fs[0], "AUC": fs[1], "paper": ["0.920", "0.895"]}
    if fs != ("0.920", "0.895"):
        bad.append(f"DGCNN-Open s1 against tab:famos_size: {fs}")
    chk.update(failed={k: v for k, v in failed.items() if v}, n_scans=n, n_subjects=ns, n_pairs=len(iu),
               n_genuine=int(gen.sum()), replicates=ei.N_BOOT, boot_seed=ei.BOOT_SEED, seconds=time.time() - t0,
               **ei.stamp())
    chk["ok"] = not bad and not chk["failed"]
    ei.atomic_json(HERE / "controls.json", {**chk, "failures": bad})
    print(f"[fzs] paper {sum(chk['paper'].values())}/{len(chk['paper'])} equal rows; DGCNN-Open against csv "
          f"{dmax:.1e}; famos_size {fs}; non-finite {chk['failed']}", flush=True)
    if not chk["ok"]:
        raise SystemExit(f"[fzs] CHECKS FAILED: {bad}")
    # new rows and provenance
    L = ["% POST HOC, descriptive. FORMA-DGCNN-Open (Open recipe, DGCNN encoder), seeds 1 and 2; same 150 scans, pairs",
         "% and subject bootstrap as the other rows. Not ranked/colored here (adding them changes the per-block ranks)."]
    P = ["# PROVENANCE: supp:tab:famos_zs, rows FORMA-DGCNN-Open (POST HOC, descriptive)", "",
         f"Script: `experiments/runs/evidence/posthoc/supp_fill/S46_famos_zs/fzs.py` (runner `fzs.sbatch`), code of "
         f"`experiments/famos_domain/size_forma.py` (metrics `ei`, bootstrap per subject {ei.N_BOOT} replicates, seed "
         f"{ei.BOOT_SEED}; percentile CI 2.5-97.5). n = {n} scans, {ns} subjects, {len(iu)} pairs "
         f"({int(gen.sum())} same person); rank-1 and mAP on {n} queries. Input: latents "
         f"`experiments/runs/evidence/dgcnn_open/famos_id/dgcnnopen_s<seed>.npz` (open_famos_id.py embed, gallery ok), "
         f"checkpoint and c of `calib_e230.json` of the run of the seed.", "",
         "| row | block | metric | size | value [95% CI] | n | c | input |", "|---|---|---|---|---|---|---|---|"]
    for (rd, tag), head in zip(BLOCKS, ("Size kept: $d_F$ with $c{=}1$", "Size kept: $d_F$ with calibrated $c$")):
        L.append(f"% block: {head}")
        for lab, m in NEW_ROWS.items():
            L.append(lab + "".join(f" & {c}" for c in cells(R, m, rd)) + r" \\")
            cal_file = ae.calib_path(OPEN[m], True).relative_to(REPO)
            for met in METS:
                for key, size in ((f"{m}|{rd}", "kept (d_F)"), (f"{m}|shape", "removed (d_P)")):
                    lo, hi, _ = fd.ci(R[key, met])
                    c = "1" if (rd == "form" and size.startswith("kept")) else (
                        f"{chk['c'][m]:.4f}" if size.startswith("kept") else "-")
                    nn = f"{n} queries" if met in ("rank1", "mAP") else f"{len(iu)} pairs"
                    P.append(f"| {lab.replace(chr(92) + 'ours{', '').replace('}', '')} | {tag} | {met} | {size} | "
                             f"{R[key, met][0]:.3f} [{lo:.3f}, {hi:.3f}] | {nn} | {c} | `dgcnn_open/famos_id/{m}.npz`, "
                             f"`{cal_file}` |")
    (HERE / "rows.tex").write_text("\n".join(L) + "\n")
    P += ["", "## Checks (before the new numbers)", "",
          f"- Existing rows redone against the paper at 3 decimals: {sum(chk['paper'].values())}/{len(chk['paper'])}.",
          "- DGCNN-Open latents: same 150 names of `ei.items('eval')` (the same scans as the other rows), gallery "
          "against the latents of the matrix " + ", ".join(f"{m} max |diff| {v['gallery_max_abs']:.1e} (tol {v['tol_Z']})"
                                                         for m, v in chk["embed"].items()) +
          ", sha256 and checkpoint equal to calib_e230.json (not the quarantined latents, wrong preprocessing).",
          f"- DGCNN-Open redone against `dgcnn_open/famos_id/size_s1234_s2345.csv`: {len(ref)} rows, maximum difference "
          f"{dmax:.1e}.",
          f"- tab:famos_size, DGCNN-Open s1 with size (calibrated c): rank-1 {fs[0]}, AUC {fs[1]} (paper 0.920 / 0.895)."]
    (HERE / "design notes (not included)").write_text("\n".join(P) + "\n")
    print((HERE / "rows.tex").read_text(), flush=True)


if __name__ == "__main__":
    if not __import__("os").environ.get("SLURM_JOB_ID"):
        raise SystemExit("only inside Slurm (srun or sbatch)")
    main()

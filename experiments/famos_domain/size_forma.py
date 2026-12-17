#!/usr/bin/env python3
"""FaMoS, recognition: size kept against removed for the FORMA models (d_F with c = 1 and with the calibrated c of each
model against d_P) and for FORMA-DGCNN Compact (3 seeds and mean), with paired delta with size - without; for the competitors
the same readings as ``size_pairs.py`` (check: equal to ``size_pairs.csv``). Same 150 scans, 11,175 pairs,
metrics and bootstrap per subject as ``external_famos_id`` (``ei.N_BOOT`` replicates, seed ``ei.BOOT_SEED``, paired).

    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/famos_domain/size_forma.py embed --seed 1234 --checkpoint <pth>
    experiments/run.sh experiments/famos_domain/size_forma.py eval
    experiments/run.sh experiments/famos_domain/size_forma.py tex
    (size_forma.sbatch: embed of the 3 seeds in parallel on CPU, then eval and tex)

``embed``: latents [s, u] of FORMA-DGCNN (``factorizeddgcnnpure`` e072 EMA of the seed) on the patches of ``ei`` with the chain
of ``ei.embed`` but on CPU (native sampling, as ``point_variants/dgcnn/famos.sbatch``), with the check on the 15
gallery scans against the latents of the matrix (``v3factorizeddgcnnpurenative*e072full``, tolerance ``ei.TOL``).
``eval``: d_F, d_F cal. and d_P of DGCNN (``fact_paired.distances`` with the c of ``backbone_ablation/compact/calib``),
saved next to the others in ``<DATA>/eval/dist``; for FORMA-Compact (s1234, s2345), FORMA-Full and FORMA-Open the
distances already on disk (c of ``factorized_calibration.csv`` and of ``massive_eval/calib``). Checks: metrics equal to
``external_famos_id/metrics.csv`` and ``massive_eval/famos_id/metrics.csv``, deltas of the competitors equal to
``famos_domain/size_pairs.csv``. ``tex``: tables in ``paper/drafts/latex_20261027`` (captions copied from
``paper/main_paper.tex``). POST HOC and DESCRIPTIVE. Outputs in ``experiments/runs/evidence/posthoc/famos_size``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import fd  # noqa: E402  (path of external_famos_id and famos, ci, wmean)
import ei  # noqa: E402
import size_pairs  # noqa: E402

EV =ei.EXPERIMENTS / "runs" / "evidence"
OUT = EV / "posthoc" / "famos_size"
DG_CALIB = EV / "backbone_ablation" / "compact" / "calib"
SEEDS = (1234, 2345, 3456)
DG = {f"dgcnn_s{s}": s for s in SEEDS}
# model -> (label, file of c, key of c)
MODELS = {"factorized_s1234": ("FORMA-Compact s1", "trainer_v3/factorized_calibration.csv", "factorized_s1234"),
          "factorized_s2345": ("FORMA-Compact s2", "trainer_v3/factorized_calibration.csv", "factorized_s2345"),
          "massive_main": ("FORMA-Full", "massive_eval/calib/main.json", "c_median"),
          "massive_open": ("FORMA-Open", "massive_eval/calib/open.json", "c_median"),
          **{m: (f"FORMA-DGCNN Compact s{SEEDS.index(s) + 1}",
                 f"backbone_ablation/compact/calib/factorizeddgcnnpurenative_s{s}/calib.json", "c_median")
             for m, s in DG.items()}}
DG_MEAN = "dgcnn_mean"
# reading with size, reading without (FORMA: d_F with c = 1 or calibrated against d_P)
SIZE = [(m, f"{m}|{k}", f"{m}|shape", r) for m in MODELS for k, r in (("form", "c=1"), ("form_cal", "c cal."))] + \
       [(f, a, b, "") for f, a, b in size_pairs.PAIRS]
TEX = ei.REPO / "paper" / "drafts" / "latex_20261027"
MAIN_TEX = ei.REPO / "paper" / "main_paper.tex"


def dg_calib(seed: int) -> dict:
    return json.loads((DG_CALIB / f"factorizeddgcnnpurenative_s{seed}" / "calib.json").read_text())


def emb_ref(seed: int) -> str:
    # tag of the FaMoS TEST latents of the matrix (point_variants/dgcnn/famos.sbatch)
    return "v3factorizeddgcnnpurenative" + ("" if seed == 1234 else f"s{seed}") + "e072full"


def embed(seed: int, checkpoint: str) -> None:
    """``ei.embed`` on CPU for one seed of DGCNN: patches of the eval set and check on the 15 gallery scans."""
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(ei.EXPERIMENTS / "recon"))
    from ws3b_latent import build_v1_model, encode
    import hashlib
    torch.set_num_threads(int(os.environ.get("DG_THREADS", "1")))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise SystemExit("embed: CPU only (native sampling)")
    cal = dg_calib(seed)
    ck = Path(cal["checkpoint"])
    if Path(checkpoint).resolve() != ck.resolve() or hashlib.sha256(ck.read_bytes()).hexdigest() != cal["sha256_checkpoint"]:
        raise SystemExit(f"embed: checkpoint different from that of the calibration of seed {seed}")
    m = f"dgcnn_s{seed}"
    device = torch.device("cpu")
    model = build_v1_model(ck, "", device)
    out_root = ei.DATA / "eval" / "emb"
    names = [p.stem for _, _, p in ei.items("eval")]
    t0 = time.time()
    z = encode(model, "eval", ei.DATA / "eval" / "ops", names, device,
               SimpleNamespace(out_root=out_root, metric=f"latent_{m}", overwrite=True))
    Z = np.stack([z[n] for n in names]).astype(np.float64)
    if Z.shape[1] != 257:
        raise SystemExit("the latents [s, u] are needed: FORMA_V3_FACTORIZED_OUT=full")
    ckj = {"device": "cpu", "torch_threads": torch.get_num_threads(), "sampling": "native",
           "Z_finite": bool(np.isfinite(Z).all()), "seconds": time.time() - t0}
    gal = [r["name"] for r in ei.fc_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    zc = encode(model, "check", ei.DATA / "check" / "ops", gal, device,
                SimpleNamespace(out_root=out_root, metric=f"latent_{m}", overwrite=True))
    with np.load(ei.fc.OUT_ROOT / "eval" / "embeddings" / f"latent_{emb_ref(seed)}_test_view.npz") as r:
        ckj["Z_galleria_famos_vs_matrice"] = ei.maxdiff(np.stack([zc[n] for n in gal]), np.stack([r[n] for n in gal]))
    ckj["tol_Z"] = ei.TOL["Z"]
    ckj["ok"] = bool(ckj["Z_galleria_famos_vs_matrice"]["max_abs"] <= ei.TOL["Z"] and ckj["Z_finite"])
    ei.atomic_savez(out_root / f"{m}.npz", Z=Z, names=np.asarray(names))
    OUT.mkdir(parents=True, exist_ok=True)
    ei.atomic_json(OUT / f"embed_{m}.json", {**ckj, "checkpoint": str(ck.relative_to(ei.REPO)),
                                             "checkpoint_sha256": cal["sha256_checkpoint"], **ei.stamp()})
    print(f"[size_forma] embed {m}: {Z.shape}, controllo {json.dumps(ckj)}", flush=True)
    if not ckj["ok"]:
        raise SystemExit(f"embed {m}: check of the gallery failed")


def dg_distances() -> dict:
    """d_F, d_F cal. and d_P of DGCNN on the pairs of ``ei``, saved as ``ei.save_dist`` (without the checks of ei)."""
    sys.path.insert(0, str(ei.REPO / "v3_work" / "trainer" / "tools"))
    import fact_paired as fp
    it = ei.items("eval")
    iu, ju = ei.pairs(len(it))
    info = {}
    for m, s in DG.items():
        if not json.loads((OUT / f"embed_{m}.json").read_text())["ok"]:
            raise SystemExit(f"{m}: check of the embedding not passed")
        cal = dg_calib(s)
        with np.load(ei.DATA / "eval" / "emb" / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != [p.stem for _, _, p in it]:
                raise SystemExit(f"{m}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        d = fp.distances(Z, iu, ju, Path(cal["checkpoint"]), (cal["c_median"], cal["c_ls"]))
        ei.atomic_savez(ei.dist_path("eval", m), names=np.asarray([p.stem for _, _, p in it]), i=iu, j=ju,
                        **{f"D_{k}": np.asarray(d[k], np.float64) for k in ("form", "form_cal", "shape")})
        info[m] = {"c": cal["c_median"], "checkpoint": cal["checkpoint"]}
    return info


def c_of(m: str) -> float:
    lab, f, k = MODELS[m]
    p = EV / f
    if p.suffix == ".csv":
        return float(next(r for r in csv.DictReader(open(p)) if r["key"] == k)["c_median"])
    return float(json.loads(p.read_text())[k])


def evaluate() -> None:
    import famos_eval as fe
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dg = dg_distances()
    ei.CKPT = {**ei.CKPT, **{m: None for m in MODELS}}            # only the keys (sources of load_columns)
    keys = sorted({k for _, a, b, _ in SIZE for k in (a, b)})
    ei.COLUMNS = [(k, k, "", False) for k in keys]
    cols, it, failed = ei.load_columns("eval")
    if any(failed.values()):
        raise SystemExit(f"non-finite distances: {failed}")
    subj_names = sorted({x for x, _, _ in it})
    subj = np.asarray([subj_names.index(x) for x, _, _ in it])
    n, ns = len(it), len(subj_names)
    iu, ju = ei.pairs(n)
    gen = subj[iu] == subj[ju]
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    W = np.where(gen[None], counts[:, subj[iu]], counts[:, subj[iu]] * counts[:, subj[ju]]).astype(np.float64)
    wq = counts[:, subj].astype(np.float64)
    R = {}
    for key in keys:                                              # as size_pairs.main
        D = np.zeros((n, n))
        D[iu, ju] = D[ju, iu] = cols[key]
        r1, ap = ei.retrieval(D, subj)
        R[key, "rank1"] = fd.wmean(r1, wq)
        R[key, "mAP"] = fd.wmean(ap, wq)
        R[key, "AUC"] = np.asarray([fe.weighted_auc(-cols[key], gen, w) for w in W])
        R[key, "EER"] = np.asarray([ei.eer(cols[key], gen, w) for w in W])
        print(f"[size_forma] {key}: rank-1 {R[key, 'rank1'][0]:.4f} AUC {R[key, 'AUC'][0]:.4f}", flush=True)
    for r in ("form", "form_cal", "shape"):                       # mean of the 3 seeds, replicate by replicate
        for met in ei.METRICS:
            R[f"{DG_MEAN}|{r}", met] = np.mean([R[f"{m}|{r}", met] for m in DG], axis=0)
    # checks: already published metrics (point and CI) and deltas of the competitors of size_pairs
    ref = {}
    for f in (ei.EVID / "metrics.csv", EV / "massive_eval" / "famos_id" / "metrics.csv"):
        with open(f, newline="") as fh:
            ref.update({(r["colonna"], r["metrica"]): (float(r["valore"]), float(r["ic_lo"]), float(r["ic_hi"]))
                        for r in csv.DictReader(fh)})
    chk_m = [max(abs(a - b) for a, b in zip((R[k][0], *fd.ci(R[k])[:2]), ref[k])) for k in R if k in ref]
    with open(fd.EVID / "size_pairs.csv", newline="") as fh:
        sp = {(r["with_size"], r["metrica"]): r for r in csv.DictReader(fh)}
    rows = []
    for fam, km, kn, rd in SIZE + [(DG_MEAN, f"{DG_MEAN}|{k}", f"{DG_MEAN}|shape", r)
                                   for k, r in (("form", "c=1"), ("form_cal", "c cal."))]:
        for met in ei.METRICS:
            d = R[kn, met] - R[km, met] if met == "EER" else R[km, met] - R[kn, met]
            lo, hi, nx = fd.ci(d)
            clo, chi, _ = fd.ci(R[km, met])
            slo, shi, _ = fd.ci(R[kn, met])
            m = km.split("|")[0]
            rows.append({"family": fam, "label": MODELS[m][0] if m in MODELS else
                         ("FORMA-DGCNN Compact, mean of 3 seeds" if m == DG_MEAN else fam), "lettura_d_F": rd,
                         "c": (c_of(m) if rd == "c cal." and m in MODELS else
                               float(np.mean([c_of(x) for x in DG])) if rd == "c cal." and m == DG_MEAN else
                               (1.0 if rd else "")),
                         "with_size": km, "without_size": kn, "metrica": met,  # data keys, kept as they are: con is with size, senza is without size
                         "con": float(R[km, met][0]), "with_lo": clo, "with_hi": chi,
                         "senza": float(R[kn, met][0]), "without_lo": slo, "without_hi": shi,
                         "delta": float(d[0]), "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx,
                         "replicates": ei.N_BOOT, "seme": ei.BOOT_SEED})
    chk_d = [max(abs(r[k] - float(sp[r["with_size"], r["metrica"]][k])) for k in ("con", "senza", "delta", "ic_lo",  # data keys, kept as they are: con is with size, senza is without size
                                                                                  "ic_hi"))
             for r in rows if (r["with_size"], r["metrica"]) in sp]
    ctrl = {"metrics_vs_pubblicate": {"n": len(chk_m), "max_abs": max(chk_m)},
            "competitors_vs_size_pairs": {"n": len(chk_d), "max_abs": max(chk_d)},
            "embed": {m: json.loads((OUT / f"embed_{m}.json").read_text())["ok"] for m in DG},
            "dgcnn": dg, "n_scans": n, "n_soggetti": ns, "n_coppie": len(iu),
            "n_coppie_same_person": int(gen.sum()), "seconds": time.time() - t0, **ei.stamp()}
    ctrl["ok"] = bool(ctrl["metrics_vs_pubblicate"]["max_abs"] <= 1e-12 and
                      ctrl["competitors_vs_size_pairs"]["max_abs"] <= 1e-12 and all(ctrl["embed"].values()) and
                      len(chk_m) == (4 * 3 + 8) * 4 and len(chk_d) == 4 * 4)
    ei.atomic_json(OUT / "controls.json", ctrl)
    if not ctrl["ok"]:
        raise SystemExit(f"checks failed: {json.dumps(ctrl)}")
    with open(OUT / "size.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# FaMoS, recognition: size kept against removed (with size - without, paired CI)", "",
          f"Generated by `experiments/famos_domain/size_forma.py eval` ({ctrl['date']}, job {ctrl['job']}). POST HOC and "
          f"DESCRIPTIVE. 15 subjects, 150 scans, 11,175 pairs; {ei.N_BOOT} replicates per subject, seed "
          f"{ei.BOOT_SEED}, paired. FORMA: with size = d_F (c = 1 or calibrated c of the model), without = d_P. "
          f"Competitors as `famos_domain/size_pairs.md`. EER: without - with (positive = size helps). Checks: "
          f"metrics equal to the published ones (max {ctrl['metrics_vs_pubblicate']['max_abs']:.1e}), competitors "
          f"equal to size_pairs.csv (max {ctrl['competitors_vs_size_pairs']['max_abs']:.1e}), DGCNN embeddings against "
          f"the matrix ok. DGCNN mean: mean of the 3 seeds replicate by replicate.", "",
          "| model | d_F | c | metric | with size [CI] | without [CI] | delta [95% CI] |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['label']} | {r['lettura_d_F'] or '-'} | {'-' if r['c'] == '' else format(r['c'], '.3f')} | "
           f"{r['metrica']} | {r['con']:.3f} [{r['with_lo']:.3f}, {r['with_hi']:.3f}] | {r['senza']:.3f} "  # data keys, kept as they are: con is with size, senza is without size
           f"[{r['without_lo']:.3f}, {r['without_hi']:.3f}] | {r['delta']:+.3f} [{r['ic_lo']:+.3f}, {r['ic_hi']:+.3f}] |"
           for r in rows if r["metrica"] in ("AUC", "rank1")]
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), f"\n[size_forma] {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------ LaTeX tables

def _f(x: float, sign: bool = False) -> str:
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "$-$")


def _ci(r: dict, k: str = "delta", lo: str = "ic_lo", hi: str = "ic_hi", sign: bool = True) -> str:
    return f"\\ci{{{_f(r[k], sign)}}}{{{_f(r[lo])}}}{{{_f(r[hi])}}}"


def _head(label: str) -> str:
    """Head of the environment of ``label`` in main_paper.tex up to ``\\begin{tabular}`` excluded (caption unchanged)."""
    src = MAIN_TEX.read_text()
    k = src.index(f"\\label{{{label}}}")
    a = max(src.rfind("\\begin{table}", 0, k), src.rfind("\\begin{table*}", 0, k))
    return src[a:src.index("\\begin{tabular}", k)]


def tex() -> None:
    with open(OUT / "size.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("con", "with_lo", "with_hi", "senza", "without_lo", "without_hi", "delta", "ic_lo", "ic_hi"):  # data keys, kept as they are: con is with size, senza is without size
            r[k] = float(r[k])
    S = {(r["with_size"], r["metrica"]): r for r in rows}
    src = MAIN_TEX.read_text()
    # tab:famos: competitors and FORMA at calibrated c (DGCNN: mean of the 3 seeds); calibrated block copied from the paper
    comp = (("NoW metr.\\ / orig.$^\\S$", "now_metrical|mm"), ("Rigid ICP", "icp|mm"), ("GW", "gw|fr"),
            ("ULRSSM", "ulrssm|pair_fr"))
    forma = (("FORMA-Compact s1", "factorized_s1234"), ("FORMA-Compact s2", "factorized_s2345"),
             ("FORMA-Full$^{\\P,\\mathrm{in}}$", "massive_main"), ("FORMA-Open$^\\P$", "massive_open"),
             ("FORMA-DGCNN Compact", DG_MEAN))

    def line(lab, key):
        a, b = S[key, "AUC"], S[key, "rank1"]
        return f"{lab} & {_f(a['con'])} & {_f(a['senza'])} & {_ci(a)} & {_f(b['con'])} & {_f(b['senza'])} & {_ci(b)} \\\\"  # data keys, kept as they are: con is with size, senza is without size
    k = src.index("\\label{tab:famos}")
    blk = src[src.rindex("\n", 0, src.index("\\emph{Supervised expression calibration", k)) + 1:src.index("\\bottomrule", k)]
    blk = blk.replace("\\multicolumn{6}", "\\multicolumn{7}").replace("\\multicolumn{2}{c}", "\\multicolumn{3}{c}")
    main = [f"% Generated by experiments/famos_domain/size_forma.py tex; source: experiments/runs/evidence/posthoc/famos_size/size.csv "
            f"(calibrated block copied from paper/main_paper.tex). Do not edit by hand.",
            # 7 columns with two CIs do not fit in one column (preview: 93 pt too many): full-page table*
            _head("tab:famos").rstrip().replace("\\begin{table}", "\\begin{table*}"),
            "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
            " & \\multicolumn{3}{c}{AUC $\\uparrow$, size \\ldots} & \\multicolumn{3}{c}{rank-1 $\\uparrow$, size \\ldots} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            "Method & kept & removed & $\\Delta$ [95\\% CI] & kept & removed & $\\Delta$ [95\\% CI] \\\\", "\\midrule"]
    main += [line(lab, k) for lab, k in comp] + ["\\midrule",
             "\\multicolumn{7}{@{}l@{}}{\\emph{FORMA, size kept: $d_F$ with calibrated $c$; removed: $d_P$; DGCNN: mean of 3 seeds}} \\\\"]
    main += [line(lab, f"{k}|form_cal") for lab, k in forma] + ["\\midrule", blk.rstrip(), "\\bottomrule",
                                                               "\\end{tabular}", "\\end{table*}", ""]
    (TEX / "tab_famos.tex").write_text("\n".join(main))
    # supp:tab:famos_zs: c = 1 (rows of the paper) and calibrated c, per model; DGCNN per seed and mean
    supp_m = (("FORMA-Compact s1", "factorized_s1234"), ("FORMA-Compact s2", "factorized_s2345"),
              ("FORMA-Full$^{\\mathrm{in}}$", "massive_main"), ("FORMA-Open", "massive_open"),
              # short labels: with "Compact" the table exceeds the page by 41 pt (preview)
              *((f"FORMA-DGCNN s{i + 1}", m) for i, m in enumerate(DG)), ("\\quad DGCNN mean", DG_MEAN))

    def sline(lab, key):
        c = [S[key, m] for m in ("rank1", "mAP", "EER", "AUC")]
        return lab + "".join(f" & {_ci(r, 'con', 'with_lo', 'with_hi', False)} & {_ci(r, 'senza', 'without_lo', 'without_hi', False)}"  # data keys, kept as they are: con is with size, senza is without size
                             for r in c) + " \\\\"
    supp = [f"% Generated by experiments/famos_domain/size_forma.py tex; source: experiments/runs/evidence/posthoc/famos_size/size.csv. "
            f"Do not edit by hand.", _head("supp:tab:famos_zs").rstrip(), "\\begin{tabular}{@{}lcccccccc@{}}",
            "\\toprule",
            " & \\multicolumn{2}{c}{rank-1 $\\uparrow$} & \\multicolumn{2}{c}{mAP $\\uparrow$} & \\multicolumn{2}{c}{EER $\\downarrow$} & \\multicolumn{2}{c}{AUC $\\uparrow$} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
            "Method & size kept & removed & size kept & removed & size kept & removed & size kept & removed \\\\"]
    for head, r in (("$d_F$ with $c{=}1$", "form"), ("$d_F$ with calibrated $c$", "form_cal")):
        supp += ["\\midrule", f"\\multicolumn{{9}}{{@{{}}l@{{}}}}{{\\emph{{Size kept: {head}; removed: $d_P$}}}} \\\\"]
        supp += [sline(lab, f"{k}|{r}") for lab, k in supp_m]
    supp += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    (TEX / "supp_tab_famos_zs.tex").write_text("\n".join(supp))
    print(f"[size_forma] tex: {TEX / 'tab_famos.tex'}, {TEX / 'supp_tab_famos_zs.tex'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "eval", "tex"))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--checkpoint", default="", help="embed: the checkpoint of the seed (the one of the calibration)")
    a = p.parse_args()
    if a.step == "embed":
        embed(a.seed, a.checkpoint)
    elif a.step == "eval":
        evaluate()
    else:
        tex()


if __name__ == "__main__":
    main()

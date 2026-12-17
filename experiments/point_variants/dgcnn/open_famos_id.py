#!/usr/bin/env python3
"""FORMA-DGCNN-Open on FaMoS, recognition: size kept (d_F with calibrated c, and c = 1) against removed (d_P), with the
same code as ``experiments/famos_domain/size_forma.py`` (same 150 scans, 11,175 pairs, metrics ``ei`` and bootstrap
per subject ``ei.N_BOOT`` / ``ei.BOOT_SEED``, paired delta with size - without; EER without - with). POST HOC and DESCRIPTIVE.

    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/point_variants/dgcnn/open_famos_id.py embed --seed 1234 --checkpoint <pth>
        (CPU; --checkpoint is the one from which eval_v3 takes the preprocessing hooks: without it, eval_v3 uses $FORMA_CKPT,
        amendment of 29/10/2026 21:53)
    experiments/run.sh experiments/point_variants/dgcnn/open_famos_id.py eval --seeds 1234
    (open_mm.sbatch: embed with the scale tables of size_forma.sbatch, then eval)

``embed``: as ``size_forma.embed`` (patches of ``ei``, CPU, native sampling) with the checkpoint and the sha256 of
``calib_e<epoch>.json`` of the run; check on the 15 gallery scans against the latents of ``famos.sbatch open``
(``<OPEN_BASE>/famos/<tag>``, tolerance ``ei.TOL``). ``eval``: d_F, d_F cal. and d_P (``fact_paired.distances``, c of the run)
in memory; FORMA-Open (distances already on disk) as a check against ``massive_eval/famos_id/metrics.csv``. Outputs in
``<OPEN_BASE>/famos_id/`` (latents, ``size_<seeds>.csv``, ``controls_<seeds>.json``); nothing under datasets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
sys.path[:0] = [str(THIS), str(THIS.parents[1] / "famos_domain")]
import fd  # noqa: E402  (path of external_famos_id and famos, ci, wmean)
import ei  # noqa: E402
import ava_embed as ae  # noqa: E402

OUT = ae.OPEN_BASE / "famos_id"
REF = "massive_open"                     # FORMA-Open: check against the published metrics
REF_METRICS = ei.EXPERIMENTS / "runs" / "evidence" / "massive_eval" / "famos_id" / "metrics.csv"


def tag(seed: int) -> str:
    return f"v3{ae.open_variant(seed)}e{ae.OPEN_EPOCH}"             # as famos.sbatch open


def calib(seed: int) -> dict:
    return json.loads(ae.calib_path(seed, True).read_text())


def embed(seed: int, checkpoint: str) -> None:
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(ei.EXPERIMENTS / "recon"))
    from ws3b_latent import build_v1_model, encode
    torch.set_num_threads(int(os.environ.get("DG_THREADS", "1")))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise SystemExit("embed: CPU only (native sampling)")
    cal = calib(seed)
    ck = Path(cal["checkpoint"])
    if Path(checkpoint).resolve() != ck.resolve():          # as size_forma.embed: hooks of eval_v3 = this checkpoint
        raise SystemExit(f"embed: --checkpoint {checkpoint} different from that of the calibration of seed {seed} ({ck})")
    if hashlib.sha256(ck.read_bytes()).hexdigest() != cal["sha256_checkpoint"]:
        raise SystemExit(f"embed: sha256 of the checkpoint different from that of the calibration of seed {seed}")
    m = ae.column(seed, True)
    device = torch.device("cpu")
    model = build_v1_model(ck, "", device)
    names = [p.stem for _, _, p in ei.items("eval")]
    t0 = time.time()
    z = encode(model, "eval", ei.DATA / "eval" / "ops", names, device,
               SimpleNamespace(out_root=OUT, metric=f"latent_{m}", overwrite=True))
    Z = np.stack([z[n] for n in names]).astype(np.float64)
    if Z.shape[1] != 257:
        raise SystemExit("the latents [s, u] are needed: FORMA_V3_FACTORIZED_OUT=full")
    ckj = {"device": "cpu", "torch_threads": torch.get_num_threads(), "sampling": "native",
           "Z_finite": bool(np.isfinite(Z).all()), "mesh_non_finite": int((~np.isfinite(Z).all(1)).sum()),
           "seconds": time.time() - t0}
    gal = [r["name"] for r in ei.fc_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    zc = encode(model, "check", ei.DATA / "check" / "ops", gal, device,
                SimpleNamespace(out_root=OUT, metric=f"latent_{m}", overwrite=True))
    t = tag(seed)
    with np.load(ae.OPEN_FAMOS / t / f"latent_{t}full_test_view.npz") as r:
        ckj["Z_galleria_famos_vs_matrice"] = ei.maxdiff(np.stack([zc[n] for n in gal]), np.stack([r[n] for n in gal]))
    ckj["tol_Z"] = ei.TOL["Z"]
    ckj["ok"] = bool(ckj["Z_galleria_famos_vs_matrice"]["max_abs"] <= ei.TOL["Z"])
    ei.atomic_savez(OUT / f"{m}.npz", Z=Z, names=np.asarray(names))
    ei.atomic_json(OUT / f"embed_{m}.json", {**ckj, "checkpoint": str(ck), "checkpoint_sha256": cal["sha256_checkpoint"],
                                            **ei.stamp()})
    print(f"[open-famos-id] embed {m}: {Z.shape}, gallery ok={ckj['ok']}", flush=True)
    if not ckj["ok"]:
        raise SystemExit(f"embed {m}: check of the gallery failed")


def evaluate(seeds: list) -> None:
    import famos_eval as fe
    sys.path.insert(0, str(ei.REPO / "v3_work" / "trainer" / "tools"))
    import fact_paired as fp
    t0 = time.time()
    it = ei.items("eval")
    n = len(it)
    iu, ju = ei.pairs(n)
    ei.CKPT = {REF: None}                                          # only FORMA-Open from the distances on disk
    ei.COLUMNS = [(f"{REF}|{r}", f"{REF}|{r}", "", False) for r in ("form", "form_cal", "shape")]
    cols, _, failed = ei.load_columns("eval")
    info = {}
    for s in seeds:                                                # non-finite -> +inf, as ei.load_columns
        m, cal = ae.column(s, True), calib(s)
        e = json.loads((OUT / f"embed_{m}.json").read_text())
        if not e["ok"]:
            raise SystemExit(f"{m}: check of the embedding not passed")
        with np.load(OUT / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != [p.stem for _, _, p in it]:
                raise SystemExit(f"{m}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        d = fp.distances(Z, iu, ju, Path(cal["checkpoint"]), (cal["c_median"], cal["c_ls"]))
        for k in ("form", "form_cal", "shape"):
            failed[f"{m}|{k}"] = int((~np.isfinite(d[k])).sum())
            cols[f"{m}|{k}"] = np.where(np.isfinite(d[k]), d[k], np.inf)
        info[m] = {"c": cal["c_median"], "checkpoint": cal["checkpoint"], "sha256": cal["sha256_checkpoint"]}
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
    with open(REF_METRICS, newline="") as fh:
        ref = {(r["colonna"], r["metrica"]): (float(r["valore"]), float(r["ic_lo"]), float(r["ic_hi"]))
               for r in csv.DictReader(fh)}
    chk = [max(abs(a - b) for a, b in zip((R[k][0], *fd.ci(R[k])[:2]), ref[k])) for k in R if k in ref]
    rows = []
    for m in [REF] + [ae.column(s, True) for s in seeds]:
        for k, rd in (("form_cal", "c cal."), ("form", "c=1")):
            km, kn = f"{m}|{k}", f"{m}|shape"
            for met in ei.METRICS:
                d = R[kn, met] - R[km, met] if met == "EER" else R[km, met] - R[kn, met]
                lo, hi, nx = fd.ci(d)
                clo, chi, _ = fd.ci(R[km, met])
                slo, shi, _ = fd.ci(R[kn, met])
                rows.append({"modello": m, "lettura_d_F": rd, "c": info[m]["c"] if m in info and rd == "c cal." else
                             ("" if rd == "c cal." else 1.0), "with_size": km, "without_size": kn, "metrica": met,
                             "con": float(R[km, met][0]), "with_lo": clo, "with_hi": chi,
                             "senza": float(R[kn, met][0]), "without_lo": slo, "without_hi": shi,
                             "delta": float(d[0]), "ic_lo": lo, "ic_hi": hi, "replicates_excluded": nx,
                             "replicates": ei.N_BOOT, "seme": ei.BOOT_SEED})
    ctrl = {"forma_open_vs_pubblicate": {"n": len(chk), "max_abs": max(chk) if chk else None},
            "coppie_non_finite": failed, "open": info, "n_scans": n, "n_soggetti": ns, "n_coppie": len(iu),
            "seconds": time.time() - t0, **ei.stamp()}
    ctrl["ok"] = bool(len(chk) == 3 * len(ei.METRICS) and max(chk) <= 1e-12)
    st = ae.seeds_tag(seeds)
    ei.atomic_json(OUT / f"controls_{st}.json", ctrl)
    if not ctrl["ok"]:
        raise SystemExit(f"FORMA-Open not reproduced on FaMoS: {ctrl['forma_open_vs_pubblicate']}")
    with open(OUT / f"size_{st}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[open-famos-id] scritti {OUT / f'size_{st}.csv'} e controls_{st}.json", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "eval"))
    p.add_argument("--seed", type=int)
    p.add_argument("--checkpoint", default="", help="embed: the checkpoint of the calibration of the seed (hooks of eval_v3)")
    p.add_argument("--seeds", default="1234")
    a = p.parse_args()
    if a.step == "embed":
        embed(a.seed, a.checkpoint)
    else:
        evaluate([int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()

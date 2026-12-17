#!/usr/bin/env python3
"""FORMA-DGCNN-Open as shortlist in "Retrieve, then verify" (fixed k = 10, protocol of ``supp:tab:retrieve_ext``):
alone and + rigid ICP on its top-10, on FaMoS TEST (150 scans, gallery = the other 149) and Ava-256 (1,000 non-crop
meshes, 200 subjects). POST HOC, DESCRIPTIVE (request of the authors of 4/11/2026).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/retrieve_dgcnn_open/rdo.py run      (rdo.sbatch: CPU node)

Everything imported from ``experiments/retrieve_verify/rv_ext.py``, NOT modified: ``metrics`` (order of the shortlist, hybrid,
retrieval, per-subject replicates of ``fe.bootstrap_counts`` with the same seed as the existing rows: FaMoS
``ei.BOOT_SEED``, Ava ``boot_seed`` of the spec), ``reproduce``, ``costs``, ``sym``, ``wall``. The shortlist keys
go through ``rx.SHORT`` (global read by ``metrics`` at every call). No new registration: ICP of ``rv.load``
(FaMoS) and ``rv_ava.load`` (Ava, facebench_distances + icp_same_mm.npz, row = query), the same as in the table.

Shortlist: ``dgcnnopen_s<seed>`` = d_F cal. with the c_median of ``calib_e230.json`` of the run (``ava_embed.calib_path``);
latents [s, u] already computed: FaMoS ``dgcnn_open/famos_id/dgcnnopen_s<seed>.npz`` (``open_famos_id.py embed``,
gallery check ok), Ava ``dgcnn_open/ava/embed/dgcnnopen_s<seed>/embeddings.npz``.

Order: (0) FORMA-Open and ICP redone and compared with ``posthoc/retrieve_ext/metrics.csv`` (value and CI) and with
``rv_ext.reproduce``; if they do not match the job stops before computing DGCNN-Open. (1) DGCNN-Open; check: the row
"alone" on FaMoS against ``dgcnn_open/famos_id/size_s1234_s2345.csv``. Time: the measurement of FORMA-DGCNN Compact
(``rv_ext.COST['dgcnn_s1234']``), same architecture (z256, w428, b4, area_meanmax, global, factorized), as
FORMA-Open uses the measurement of FORMA-DN Compact. Outputs here: ``results.json``, ``rows.tex``.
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

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
sys.path.insert(0, str(REPO / "experiments/retrieve_verify"))
import rv_ext as rx  # noqa: E402  (read only; puts ei, fact_paired, rv on the path)
sys.path.append(str(REPO / "experiments/point_variants/dgcnn"))
import ava_embed as ae  # noqa: E402  (configurazione di FORMA-DGCNN-Open: calib_path, OPEN_BASE)

ei = rx.ei
ICP, K = rx.ICP, rx.K
SEEDS = (1234, 2345)
FAM = ae.OPEN_BASE / "famos_id"
PUB = rx.OUT / "metrics.csv"                       # the printed rows of supp:tab:retrieve_ext
SIZE = FAM / "size_s1234_s2345.csv"
# printed cells of FORMA-Open, FaMoS (draft main.tex, supp:tab:retrieve_ext)
PRINTED = {("famos", "open", "solo", "rank1"): "\\ci{0.887}{0.840}{0.933}",
           ("famos", "open", "ibrido", "rank1"): "\\ci{0.947}{0.907}{0.980}",
           ("famos", "open", "solo", "mAP"): "\\ci{0.692}{0.610}{0.771}",
           ("famos", "open", "ibrido", "mAP"): "\\ci{0.721}{0.647}{0.792}"}
TOL = 1e-12


def calib(seed: int) -> tuple[Path, float]:
    cal = json.loads(ae.calib_path(seed, True).read_text())
    return Path(cal["checkpoint"]), float(cal["c_median"])


def famos() -> tuple[dict, np.ndarray, dict, dict]:
    import rv
    import fact_paired as fp
    D0, subj, failed = rv.load()
    names = [p.stem for _, _, p in ei.items(rx.S)]
    n = len(names)
    iu, ju = ei.pairs(n)
    D = {ICP: D0["icp|mm"], "open": D0["massive_open|form_cal"]}
    src = {ICP: "datasets/FAMOS/external_id/eval/dist/icp.npz D_mm (rv.load)",
           "open": "datasets/FAMOS/external_id/eval/dist/massive_open.npz D_form_cal (rv.load)"}
    ck = {"rv_load_non_finite": failed}
    for sd in SEEDS:
        m, (ckp, c) = ae.column(sd, True), calib(sd)
        e = json.loads((FAM / f"embed_{m}.json").read_text())
        if not e["ok"] or Path(e["checkpoint"]).resolve() != ckp.resolve():
            raise SystemExit(f"{m}: FaMoS embeddings not validated or of another checkpoint")
        with np.load(FAM / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{m}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        D[m] = rx.sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        src[m] = f"{rx.rel(FAM / f'{m}.npz')}; fact_paired.distances form_cal c={c:.4f}"
    return D, subj, src, ck


def ava() -> tuple[dict, np.ndarray, dict, dict, int]:
    import rv_ava
    import fact_paired as fp
    import fm_eval as fm
    s = rv_ava.acc.load(rv_ava.SPEC)
    D0, subj, dsrc, ck0 = rv_ava.load(s)
    subjects = sorted(s["subjects"])
    keys = [(x, t) for x in subjects for t in rv_ava.NOCROP]               # the order of rv_ava.load
    idx = fm.be.zes.Index(subjects)
    pos = np.asarray([idx.pos[k] for k in keys])
    n = len(keys)
    iu, ju = np.triu_indices(n, 1)
    D = {ICP: D0[rv_ava.ICP], "open": D0["open|form_cal"]}
    src = {ICP: dsrc[rv_ava.ICP], "open": dsrc["open|form_cal"]}
    ck = {"rv_ava_load": ck0}
    for sd in SEEDS:
        m, (ckp, c) = ae.column(sd, True), calib(sd)
        e = json.loads((ae.OUT_OPEN / m / "embed.json").read_text())
        Z, ck_emb = rv_ava.ce.embeddings(Path(e["npz"]), idx)
        if ck_emb.resolve() != ckp.resolve():
            raise SystemExit(f"{m}: embeddings with checkpoint {ck_emb}, expected {ckp}")
        Z = Z[pos]
        ck[f"{m}|ava_mesh_Z_non_finiti"] = int((~np.isfinite(Z).all(1)).sum())
        D[m] = rx.sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        src[m] = f"{rx.rel(Path(e['npz']))}; fact_paired.distances form_cal c={c:.4f}"
    return D, subj, src, ck, int(s["boot_seed"])


def ci(x: np.ndarray) -> tuple:
    return tuple(float(v) for v in np.percentile(x[1:], [2.5, 97.5])) if len(x) > 1 else ("", "")


def tex_ci(x: np.ndarray) -> str:
    return "\\ci{%.3f}{%.3f}{%.3f}" % (x[0], *ci(x))


def reproduce(R: dict) -> dict:
    """FORMA-Open and ICP against the rows of retrieve_ext (value, CI; all metrics) and the printed cells."""
    with open(PUB, newline="") as fh:
        pub = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2)}
    cells, worst = {}, 0.0
    for key, x in R.items():
        i, r = pub[key]
        lo, hi = ci(x)
        d = abs(float(x[0]) - float(r["valore"]))
        if lo != "":
            d = max(d, abs(lo - float(r["ic_lo"])), abs(hi - float(r["ic_hi"])))
        worst = max(worst, d)
        cells["|".join(key)] = {"fonte": f"{rx.rel(PUB)}:{i}", "valore": float(x[0]), "ic": [lo, hi], "max_abs": d}
    printed = {"|".join(k): {"stampata": v, "rifatta": tex_ci(R[k]), "uguale": tex_ci(R[k]) == v} for k, v in PRINTED.items()}
    old = rx.reproduce(R)                                                # against rv / rv_ava (published rows)
    ok = worst <= TOL and all(p["uguale"] for p in printed.values()) and all(v["max_abs"] <= TOL for v in old.values())
    return {"ok": bool(ok), "max_abs_retrieve_ext": worst, "celle": cells, "stampate": printed, "rv_ext.reproduce": old}


def solo_vs_size(R: dict) -> dict:
    """DGCNN-Open alone on FaMoS against open_famos_id (size_s1234_s2345.csv, c cal.)."""
    with open(SIZE, newline="") as fh:
        ref = {(r["modello"], r["metrica"]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2) if r["lettura_d_F"] == "c cal."}
    out = {}
    for sd in SEEDS:
        m = ae.column(sd, True)
        for met in ("rank1", "mAP"):
            i, r = ref[(m, met)]
            x = R[("famos", m, "solo", met)]
            lo, hi = ci(x)
            out[f"{m}|{met}"] = {"fonte": f"{rx.rel(SIZE)}:{i}", "max_abs": max(abs(float(x[0]) - float(r["con"])),
                                                                               abs(lo - float(r["with_lo"])), abs(hi - float(r["with_hi"])))}
    out["ok"] = all(v["max_abs"] <= TOL for v in out.values())
    return out


def run(_a) -> None:
    t0 = time.time()
    ck: dict = {}
    Df, sf, srcf, c1 = famos()
    Da, sa, srca, c2, seed_ava = ava()
    ck.update(c1)
    ck.update(c2)
    sets = (("famos", Df, sf, ei.BOOT_SEED, srcf), ("ava", Da, sa, seed_ava, srca))
    R, F = {}, {}
    rx.SHORT = {"open": "FORMA-Open"}                                     # (0) only the row already printed
    for ds, D, sj, sd, src in sets:
        r, f = rx.metrics(ds, D, sj, sd, src, ck)
        R.update(r), F.update(f)
    rep = reproduce(R)
    print(f"[rdo] reproduction ok={rep['ok']} max_abs={rep['max_abs_retrieve_ext']:.2e} "
          f"{json.dumps(rep['stampate'])}", flush=True)
    if not rep["ok"]:
        ei.atomic_json(THIS / "results.json", {"reproduction": rep, "controlli": ck, **ei.stamp()})
        raise SystemExit("FORMA-Open / ICP not reproduced: no new numbers")
    rx.SHORT = {ae.column(s, True): f"FORMA-DGCNN-Open s{s}" for s in SEEDS}   # (1) the new rows
    for ds, D, sj, sd, src in sets:
        r, f = rx.metrics(ds, D, sj, sd, src, ck)
        R.update(r), F.update(f)
    ck["solo_famos_vs_open_famos_id"] = solo_vs_size(R)
    T, verify, csrc, ck["cost"] = rx.costs()
    t_dg = T["dgcnn_s1234"]
    tm = {"solo": t_dg, "ibrido": t_dg + verify}
    rows = []
    for (ds, key, role, met), x in R.items():
        lo, hi = ci(x)
        rows.append({"dataset": ds, "shortlist": key, "ruolo": role, "k": K if role == "ibrido" else "-", "metrica": met,
                     "valore": float(x[0]), "ic_lo": lo, "ic_hi": hi, "replicates": ei.N_BOOT if len(x) > 1 else "",
                     "seme_bootstrap": (ei.BOOT_SEED if ds == "famos" else seed_ava) if len(x) > 1 else "",
                     "fonte": F[(ds, key, role)]})
    for role, t in tm.items():
        for met, v in (("muro_s", t), ("icp_all_pairs_on_this", T[ICP] / t)):
            rows.append({"dataset": f"cost_N{rx.N_COST}", "shortlist": "dgcnnopen", "ruolo": role,
                         "k": K if role == "ibrido" else "-", "metrica": met, "valore": v, "ic_lo": "", "ic_hi": "",
                         "replicates": "", "seme_bootstrap": "",
                         "fonte": csrc["dgcnn_s1234"] + " (FORMA-DGCNN Compact, same architecture)"
                         + (f" + {csrc['verifica']}" if role == "ibrido" else "")})
    ei.atomic_json(THIS / "results.json", {"note": "POST HOC, descriptive; fixed k = 10", "righe": rows,
                                           "reproduction": rep, "controlli": ck, "seconds": time.time() - t0,
                                           **ei.stamp()})
    L = ["% POST HOC, descriptive. FORMA-DGCNN-Open (d_F cal.) as shortlist, fixed k=10; columns and protocol of "
         "supp:tab:retrieve_ext.",
         "% Time: end-to-end measurement of FORMA-DGCNN Compact (same architecture), as FORMA-Open uses that of "
         "FORMA-DN Compact."]
    for sd in SEEDS:
        m = ae.column(sd, True)
        pct = "%.1f\\%% / %.1f\\%%" % tuple(100 * R[(ds, m, "ibrido", "fraction_coppie")][0] for ds in ("famos", "ava"))
        L.append("\\midrule")
        for role, name, p in (("solo", "FORMA-DGCNN-Open" + ("" if sd == 1234 else f", seed {SEEDS.index(sd) + 1}"), "--"),
                              ("ibrido", "\\quad + rigid ICP, $k{=}10$", pct)):
            f = T[ICP] / tm[role]
            L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (
                name, tex_ci(R[("famos", m, role, "rank1")]), tex_ci(R[("ava", m, role, "rank1")]), p,
                tex_ci(R[("famos", m, role, "mAP")]), rx.wall(tm[role]),
                ("%.0f" % f if f >= 10 else "%.1f" % f) + "$\\times$"))
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L[2:]), flush=True)
    print(f"[rdo] alone FaMoS vs open_famos_id ok={ck['solo_famos_vs_open_famos_id']['ok']}; {time.time() - t0:.0f}s",
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run",))
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    run(a)


if __name__ == "__main__":
    main()

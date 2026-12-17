#!/usr/bin/env python3
"""New rows of ``supp:tab:retrieve_ext``: FORMA-Compact (s1234, d_F c = 1) and FORMA-Full (d_F cal., IN-DOMAIN on
FaMoS) as shortlists, alone and + rigid ICP on the top-10, on FaMoS TEST and Ava-256. POST HOC, DESCRIPTIVE; no
new distance.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S47_retrieve_ext/sf_retrieve_ext.py   (.sbatch)

Everything from ``experiments/retrieve_verify/rv_ext.py`` and ``posthoc/retrieve_dgcnn_open/rdo.py``, NOT modified: ``rx.metrics``
(k = 10, replicates per subject: FaMoS ``ei.BOOT_SEED``, Ava ``boot_seed`` of the spec), ``rx.costs``, ``rx.wall``,
``rdo.reproduce``. Matrices: FaMoS ``rv.load`` (the columns of ``supp:tab:retrieve``), Ava ``rv_ava.load`` (those of
``ava_gallery``). Readings: Compact d_F c = 1 on both (the row "s1, c=1" of ``supp:tab:retrieve``), Full d_F cal.

Time, rule of the rows FORMA-Open / FORMA-DGCNN-Open (same architecture = same measurement): "FaMoS / synthetic" =
projection of FORMA-Open on the 150 patches (``cost_famos/results.json``, ``config.dn_open``) / end-to-end measurement of
FORMA-DN Compact (``rx.costs``, ``e2e_measured.csv``). Check of the architecture: equal state_dict shapes.

Order: (0) FORMA-Open and ICP redone against ``posthoc/retrieve_ext/metrics.csv`` and the printed cells
(``rdo.reproduce``), and the printed time cells of FORMA-Open; otherwise stop. (1) Compact and Full; check against
``retrieve_verify/metrics.csv`` (FaMoS) and ``retrieve_verify/ava_gallery/metrics.csv`` (Ava). Outputs: ``results.json``,
``rows.tex``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/runs/evidence/posthoc/retrieve_dgcnn_open"))
import rdo  # noqa: E402  (read only; puts rv_ext, ei, rv on the path)

rx, ei = rdo.rx, rdo.ei
ICP, K = rx.ICP, rx.K
EV = REPO / "experiments/runs/evidence"
COST_FAMOS = EV / "posthoc" / "cost_famos" / "results.json"
RV_CSV = EV / "retrieve_verify" / "metrics.csv"
AVA_CSV = EV / "retrieve_verify" / "ava_gallery" / "metrics.csv"
VER = "ICP + Chamfer in mm"
TOL = 1e-12
# key: (label, FaMoS column of rv.load, Ava column of rv_ava.load)
NEW = {"compact": ("\\ours{FORMA-Compact} s1, $c{=}1$", "factorized_s1234|form", "s1234|form"),
       "full": ("\\ours{FORMA-Full}$^{\\mathrm{in}}$, cal.", "massive_main|form_cal", "main|form_cal")}
# printed time cells of FORMA-Open (supp:tab:retrieve_ext)
PRINTED_T = {"solo": ("23.7 / 41.6\\,min", "146 / 83$\\times$"), "ibrido": ("30.7 / 48.6\\,min", "113 / 71$\\times$")}


def tm(a: float, b: float) -> str:
    """'FaMoS / synthetic' with the unit written once if it is the same (as the FORMA-Open row)."""
    x, y = rx.wall(a), rx.wall(b)
    ux, uy = x.split("\\,")[1], y.split("\\,")[1]
    return f"{x.split(chr(92) + ',')[0]} / {y}" if ux == uy else f"{x} / {y}"


def fac(*xs: float) -> str:
    return " / ".join("%.0f" % x if x >= 10 else "%.1f" % x for x in xs) + "$\\times$"


def famos() -> tuple[dict, np.ndarray, dict]:
    import rv
    D0, subj, failed = rv.load()
    D = {ICP: D0["icp|mm"], "open": D0["massive_open|form_cal"], **{k: D0[f] for k, (_, f, _) in NEW.items()}}
    cols = {ICP: "icp|mm", "open": "massive_open|form_cal", **{k: f for k, (_, f, _) in NEW.items()}}
    src = {k: f"datasets/FAMOS/external_id/eval/dist/{c.split('|')[0]}.npz D_{c.split('|')[1]} (rv.load)"
           for k, c in cols.items()}
    return D, subj, src


def ava() -> tuple[dict, np.ndarray, dict, dict, int]:
    import rv_ava
    s = rv_ava.acc.load(rv_ava.SPEC)
    D0, subj, dsrc, ck = rv_ava.load(s)
    cols = {ICP: rv_ava.ICP, "open": "open|form_cal", **{k: a for k, (_, _, a) in NEW.items()}}
    return {k: D0[c] for k, c in cols.items()}, subj, {k: dsrc[c] for k, c in cols.items()}, ck, int(s["boot_seed"])


def arch() -> dict:
    """Shapes of the state_dict of the three DN checkpoints (Compact, Open, Full): the same time measurement holds for all."""
    try:
        import torch
        cks = {"compact": ei.CKPT["factorized_s1234"],
               **{m: REPO / json.loads((EV / "massive_eval" / "calib" / f"{f}.json").read_text())["checkpoint"]
                  for m, f in (("open", "open"), ("full", "main"))}}
        shp = {}
        for m, p in cks.items():
            obj = torch.load(p, map_location="cpu", weights_only=False)
            sd = next((obj[k] for k in ("state_dict", "model_state_dict", "model", "ema") if isinstance(obj.get(k), dict)), obj)
            shp[m] = {k: tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
        n = {m: int(sum(int(np.prod(s)) for s in v.values())) for m, v in shp.items()}
        return {"checkpoint": {m: rx.rel(p) for m, p in cks.items()}, "tensori": {m: len(v) for m, v in shp.items()},
                "parametri": n, "forme_equal": shp["compact"] == shp["open"] == shp["full"]}
    except Exception as exc:  # noqa: BLE001  (check not available: it is declared, the numbers do not depend on it)
        return {"errore": f"{type(exc).__name__}: {exc}"}


def against(R: dict, path: Path, cells: list) -> dict:
    """max |value, CI| of the cells R against the rows (tipo, colonna, verifier, k, metrica) of a metrics.csv."""
    with open(path, newline="") as fh:
        pub = {(r["tipo"], r["colonna"], r["verifier"], r["k"], r["metrica"]): (i, r)
               for i, r in enumerate(csv.DictReader(fh), 2)}
    out = {}
    for rk, pk in cells:
        i, r = pub[pk]
        x = R[rk]
        d = abs(float(x[0]) - float(r["valore"]))
        if len(x) > 1 and r["ic_lo"] != "":
            lo, hi = rdo.ci(x)
            d = max(d, abs(lo - float(r["ic_lo"])), abs(hi - float(r["ic_hi"])))
        out["|".join(rk)] = {"fonte": f"{rx.rel(path)}:{i}", "valore": float(r["valore"]), "max_abs": d}
    return out


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    t0 = time.time()
    Df, sf, srcf = famos()
    Da, sa, srca, cka, seed_ava = ava()
    ck: dict = {"rv_ava_load": cka}
    sets = (("famos", Df, sf, ei.BOOT_SEED, srcf), ("ava", Da, sa, seed_ava, srca))
    R, F = {}, {}
    rx.SHORT = {"open": "FORMA-Open"}                                     # (0) only the already printed row
    for ds, D, sj, sd, src in sets:
        r, f = rx.metrics(ds, D, sj, sd, src, ck)
        R.update(r), F.update(f)
    rep = rdo.reproduce(R)
    T, verify, csrc, ck["cost"] = rx.costs()
    cf = json.loads(COST_FAMOS.read_text())
    dn = cf["config"]["dn_open"]
    t_f, t_s = float(dn["proiezione_1e4_s_mediana"]), T["open"]
    ck["tempo"] = {"famos_dn_open_s": t_f, "sintetiche_dn_compact_s": t_s, "verifica_s": verify, "icp_s": T[ICP],
                   "fonte_famos": f"{rx.rel(COST_FAMOS)} config.dn_open.proiezione_1e4_s_mediana (job <job>)",
                   "fonte_sintetiche": csrc["open"], "fonte_verifica": csrc["verifica"],
                   "ibrido_famos_vs_cost_famos_rel": abs(t_f + verify - float(dn["ibrido_1e4_s"])) / float(dn["ibrido_1e4_s"]),
                   "verifica_vs_cost_famos_rel": abs(verify - float(cf["verifica_icp_s"])) / verify}
    times = {"solo": (t_f, t_s), "ibrido": (t_f + verify, t_s + verify)}
    tcell = {role: (tm(*t), fac(T[ICP] / t[0], T[ICP] / t[1])) for role, t in times.items()}
    ck["tempo"]["celle_open"] = {role: {"stampate": PRINTED_T[role], "rifatte": tcell[role],
                                        "equal": tcell[role] == PRINTED_T[role]} for role in tcell}
    ok = (rep["ok"] and all(v["equal"] for v in ck["tempo"]["celle_open"].values())
          and ck["tempo"]["ibrido_famos_vs_cost_famos_rel"] <= 1e-9 and ck["tempo"]["verifica_vs_cost_famos_rel"] <= 1e-9)
    print(f"[sf-retrieve-ext] reproduction ok={ok} max_abs={rep['max_abs_retrieve_ext']:.2e} "
          f"times {json.dumps(ck['tempo']['celle_open'])}", flush=True)
    res = {"note": "POST HOC, descriptive; fixed k = 10", "reproduction": rep, "controlli": ck}
    if not ok:
        ei.atomic_json(THIS / "results.json", {**res, **ei.stamp()})
        raise SystemExit("FORMA-Open / ICP / times not reproduced: no new numbers")
    rx.SHORT = {k: lab for k, (lab, _, _) in NEW.items()}                # (1) the new rows
    for ds, D, sj, sd, src in sets:
        r, f = rx.metrics(ds, D, sj, sd, src, ck)
        R.update(r), F.update(f)
    cross = {}
    for k, (_, cf_, ca) in NEW.items():
        cross.update(against(R, RV_CSV, [
            (("famos", k, "solo", "rank1"), ("solo", cf_, "-", "-", "rank1")),
            (("famos", k, "solo", "mAP"), ("solo", cf_, "-", "-", "mAP")),
            (("famos", k, "ibrido", "rank1"), ("ibrido", cf_, VER, str(K), "rank1")),
            (("famos", k, "ibrido", "mAP"), ("ibrido", cf_, VER, str(K), "mAP")),
            (("famos", k, "ibrido", "delta_rank1_vs_icp"), ("delta_vs_verifier", cf_, VER, str(K), "rank1")),
            (("famos", k, "ibrido", "fraction_coppie"), ("coppie_distinte", cf_, "-", str(K), "fraction_coppie_distinte"))]))
        cross.update(against(R, AVA_CSV, [
            (("ava", k, "solo", "rank1"), ("solo", ca, "-", "-", "rank1")),
            (("ava", k, "solo", "mAP"), ("solo", ca, "-", "-", "mAP")),
            (("ava", k, "ibrido", "rank1"), ("ibrido", ca, VER, str(K), "rank1")),
            (("ava", k, "ibrido", "fraction_coppie"), ("cost", ca, VER, str(K), "fraction_coppie"))]))
    cross_ok = all(v["max_abs"] <= TOL for v in cross.values())
    ck["architettura"] = arch()
    rows = []
    for (ds, key, role, met), x in R.items():
        lo, hi = rdo.ci(x)
        rows.append({"dataset": ds, "shortlist": key, "ruolo": role, "k": K if role == "ibrido" else "-", "metrica": met,
                     "valore": float(x[0]), "ic_lo": lo, "ic_hi": hi, "replicates": ei.N_BOOT if len(x) > 1 else "",
                     "seme_bootstrap": (ei.BOOT_SEED if ds == "famos" else seed_ava) if len(x) > 1 else "",
                     "fonte": F[(ds, key, role)]})
    ei.atomic_json(THIS / "results.json", {**res, "controllo_rv_rv_ava": {"ok": cross_ok, **cross}, "righe": rows,
                                          "tempi_s": times, "seconds": time.time() - t0, **ei.stamp()})
    if not cross_ok:
        raise SystemExit("Compact / Full different from retrieve_verify or ava_gallery")
    L = ["% POST HOC, descriptive. Generated by sf_retrieve_ext.py; rows for supp:tab:retrieve_ext (k=10 fixed).",
         "% Compact: d_F c=1 on both datasets (row 's1, c=1' of supp:tab:retrieve); Full: d_F cal., in-domain on FaMoS.",
         "% Time 'FaMoS / synthetic': FORMA-Open projection on the 150 patches / FORMA-DN Compact measured end to end "
         "(same DN architecture, the rule of the FORMA-Open row)."]
    for k, (lab, _, _) in NEW.items():
        pct = "%.1f\\%% / %.1f\\%%" % tuple(100 * R[(ds, k, "ibrido", "fraction_coppie")][0] for ds in ("famos", "ava"))
        L.append("\\midrule")
        for role, name, p in (("solo", lab, "--"), ("ibrido", "\\quad + rigid ICP, $k{=}10$", pct)):
            L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (
                name, rdo.tex_ci(R[("famos", k, role, "rank1")]), rdo.tex_ci(R[("ava", k, role, "rank1")]), p,
                rdo.tex_ci(R[("famos", k, role, "mAP")]), *tcell[role]))
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L[3:]), flush=True)
    print(f"[sf-retrieve-ext] check rv/rv_ava ok={cross_ok}; architecture {json.dumps(ck['architettura'])[:400]}; "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

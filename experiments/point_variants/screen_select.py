#!/usr/bin/env python3
"""Selection rule of PREREG_point.md (sec. 4) on the outputs of the screening: bb_compact.py matrix and rs with
--outdir. Standard library only (runs on the login node). Writes <outdir>/selection.md and selection.json and prints the table.

    python3 experiments/point_variants/screen_select.py [--outdir experiments/runs/evidence/point_variants/screen] [--seed 1234]
    python3 experiments/point_variants/screen_select.py --outdir .../confirm --confirm <arm>[,<arm>]
--confirm: means over the seeds 1234, 2345, 3456 (1234 from the matrix of the screening, --screen) and outcome
supera (beats) / recupera (recovers) / non recupera (does not recover) (sec. 4, confirmation).
"""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CELLS = [(d, gt, col) for d in ("hifi3d", "facescape", "faceverse") for gt, col in (("fr", "form_cal"), ("sr", "shape"))]
# PREREG sec. 4: DiffusionNet rerun, mean of the 3 seeds (part A); recomputed from the matrix and compared
DN_C = {("hifi3d", "fr"): 0.711, ("facescape", "fr"): 0.653, ("faceverse", "fr"): 0.302,
        ("hifi3d", "sr"): 0.616, ("facescape", "sr"): 0.757, ("faceverse", "sr"): 0.288}
RERUN, PN = "factorizeddnrerun", "factorizedpointnetpure"
P0 = "factorizedpnctrlpure"
ARMS = ("factorizedpnstratpure", "factorizedpnfourierpure", "factorizedbpspure", "factorizeddgcnnpure")
SEEDS_A = (1234, 2345, 3456)
MARGIN, SECOND, TIE = 0.02, 0.02, 0.005
EV = REPO / "experiments/runs/evidence"
EMB = [EV / "trainer_v3/ablations/c3f_eval" / v for v in ("form_hifi", "form_devfs", "form_fv_expr")] + \
    [EV / "faceverse_neutral/embed"]                                     # the 4 views of cpu/cpu_embed.py


def label(arm, seed):
    """Label of the arms of the screening: <arm>native (bb_compact.NATIVE, cpu/cpu_embed.NATIVE)."""
    return f"{arm}native_s{seed}"


def check_native(arm, seed):
    """Every embedding (cpu_embed.json = the line [cpu-result]) and the calibration of the run made with native sampling."""
    v = f"{arm}native" + ("" if seed == 1234 else f"s{seed}")
    bad = []
    for root in EMB:
        hits = sorted(root.glob(f"data_*/scale_v3{v}fulle072_embed/cpu_embed.json"))
        if len(hits) != 1 or json.loads(hits[0].read_text()).get("sampling") != "native":
            bad.append(f"{root.name}: {[json.loads(h.read_text()).get('sampling') for h in hits] or 'missing'}")
    sp = EV / "backbone_ablation/compact/calib" / label(arm, seed) / "sampling.txt"
    if not sp.exists() or sp.read_text().strip() != "native":
        bad.append(f"calib: {sp.read_text().strip() if sp.exists() else 'missing'}")
    if bad:
        raise SystemExit(f"{arm} s{seed}: sampling not native ({'; '.join(bad)}): stop (PREREG_point.md)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=REPO / "experiments/runs/evidence/point_variants/screen")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--confirm", default="")
    ap.add_argument("--screen", type=Path, default=REPO / "experiments/runs/evidence/point_variants/screen")
    a = ap.parse_args()
    if a.confirm:
        return confirm(a)
    rho, stab = read(a.outdir)
    return screen(a, rho, stab)


def read(outdir):
    rho, stab = {}, {}
    for r in csv.DictReader(open(outdir / "matrix" / "spearman.csv")):
        m, _, col = r["colonna"].partition("|")
        if r["insieme_righe"] == "nocrop" and r["perturbazione"] == "-" and r["passo"] == "common":
            rho[(m, r["dominio"], r["gt"], col)] = float(r["rho"])
    for r in csv.DictReader(open(outdir / "rank_stability" / "summary_xdisc.csv")):
        m, _, col = r["metodo"].partition("|")
        if r["riferimento"] == "ref_fixed" and r["metrica"] == "spearman" and r["sottoinsieme"] == "tutte":
            stab[(m, r["dominio"], col)] = float(r["mediana"])
    return rho, stab


def dn_ref(rho):
    dn = [sum(rho[(f"{RERUN}_s{s}", d, gt, col)] for s in SEEDS_A) / 3 for d, gt, col in CELLS]
    assert all(abs(x - DN_C[(d, gt)]) < 0.0015 for x, (d, gt, _) in zip(dn, CELLS)), dn   # = PREREG, rounded
    return dn


def confirm(a):
    arms = a.confirm.split(",")
    dn = dn_ref(read(a.outdir)[0])
    S_dn = sum(dn) / 6
    L = [f"Confirmation with 3 seeds (PREREG_point.md sec. 4): means of the seeds 1234 ({a.screen.name}), 2345, 3456 ({a.outdir})",
         "", "| arm | " + " | ".join(f"{gt.upper()} {d}" for d, gt, _ in CELLS) +
         " | S | min(cell - DN) | stab. FaceScape | outcome |", "|" + "---|" * 11,
         "| DN rerun (mean of 3 seeds) | " + " | ".join(f"{x:.3f}" for x in dn) + f" | {S_dn:.4f} | | | |"]
    out = {}
    for arm in arms:
        V, ST = [], []
        for s in SEEDS_A:
            rho, stab = read(a.screen if s == 1234 else a.outdir)
            check_native(arm, s)
            V.append([rho[(label(arm, s), d, gt, c)] for d, gt, c in CELLS])
            ST.append(sum(stab[(label(arm, s), "facescape", c)] for c in ("form_cal", "shape")) / 2)
        v = [sum(x) / 3 for x in zip(*V)]
        S, ok = sum(v) / 6, all(x >= y - MARGIN for x, y in zip(v, dn))
        verdict = "supera" if ok and S > S_dn else ("recupera" if ok else "non recupera")
        out[arm] = {"cells_mean": v, "cells_per_seed": V, "S": S, "ok": ok, "verdict": verdict,
                    "stab_fs_per_seed": ST}
        L.append(f"| {arm} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {S:.4f} | "
                 f"{min(x - y for x, y in zip(v, dn)):+.3f} | {sum(ST) / 3:.3f} | {verdict} |")
    text = "\n".join(L) + "\n"
    (a.outdir / "confirm.md").write_text(text)
    (a.outdir / "confirm.json").write_text(json.dumps({"dn": dn, "S_dn": S_dn, "arms": out}, indent=1) + "\n")
    print(text)


def screen(a, rho, stab):
    def cells(m):
        return [rho.get((m, d, gt, col)) for d, gt, col in CELLS]

    dn = dn_ref(rho)
    pn = {s: cells(f"{PN}_s{s}") for s in SEEDS_A}
    rows = {}
    for arm in (P0,) + ARMS:
        check_native(arm, a.seed)
        m = label(arm, a.seed)
        v = cells(m)
        if any(x is None for x in v):
            raise SystemExit(f"{m}: cells missing in the matrix")
        st = [stab.get((m, "facescape", c)) for c in ("form_cal", "shape")]
        rows[arm] = {"cells": v, "S": sum(v) / 6, "min_gap": min(x - y for x, y in zip(v, dn)),
                     "ok": all(x >= y - MARGIN for x, y in zip(v, dn)),
                     "stab_fs": sum(st) / 2 if None not in st else None, "stab_fs_dF_dP": st}
    # step 1: P0 within the range of the 3 seeds of pointnet_pure +- 0.03 on FaceScape FR and SR
    fs = [CELLS.index(("facescape", "fr", "form_cal")), CELLS.index(("facescape", "sr", "shape"))]
    p0_ok = all(min(pn[s][i] for s in SEEDS_A) - 0.03 <= rows[P0]["cells"][i] <= max(pn[s][i] for s in SEEDS_A) + 0.03
                for i in fs)
    # steps 2-4
    ok = [x for x in ARMS if rows[x]["ok"]]
    pool = ok or list(ARMS)
    rank = sorted(pool, key=lambda x: -rows[x]["S"])
    if len(rank) > 1 and rows[rank[0]]["S"] - rows[rank[1]]["S"] < TIE:          # tie-break: FaceScape stability
        top = [x for x in rank if rows[rank[0]]["S"] - rows[x]["S"] < TIE]
        top.sort(key=lambda x: -(rows[x]["stab_fs"] or -1))
        rank = top + [x for x in rank if x not in top]
    win = rank[0]
    to3 = [win] + ([rank[1]] if len(rank) > 1 and rows[rank[1]]["S"] >= rows[win]["S"] - SECOND else [])
    S_dn = sum(dn) / 6
    head = "| arm | " + " | ".join(f"{gt.upper()} {d}" for d, gt, _ in CELLS) + \
        " | S | min(cell - DN) | constraint | stab. FaceScape (d_F, d_P) |"
    L = [f"Screening seed {a.seed} (PREREG_point.md sec. 4), {a.outdir}", "", head, "|" + "---|" * 11]
    L.append("| DN rerun (mean of 3 seeds) | " + " | ".join(f"{x:.3f}" for x in dn) + f" | {S_dn:.4f} | | | |")
    L.append("| pure PointNet (mean of 3 seeds) | " + " | ".join(f"{sum(pn[s][i] for s in SEEDS_A) / 3:.3f}"
                                                         for i in range(6)) +
             f" | {sum(sum(p) for p in pn.values()) / 18:.4f} | | | |")
    for arm, r in rows.items():
        st = r["stab_fs_dF_dP"]
        sf = "-" if r["stab_fs"] is None else f"{r['stab_fs']:.3f} ({st[0]:.3f}, {st[1]:.3f})"
        L.append(f"| {arm} | " + " | ".join(f"{x:.3f}" for x in r["cells"]) +
                 f" | {r['S']:.4f} | {r['min_gap']:+.3f} | {'OK' if r['ok'] else 'NO'} | {sf} |")
    L += ["", f"- P0 within the range of pointnet_pure +- 0.03 on FaceScape FR and SR: {'YES' if p0_ok else 'NO (stop)'}",
          f"- arms meeting the constraint: {ok or 'none (winner below the constraint at screening)'}",
          f"- winner: {win} (S {rows[win]['S']:.4f}); to 3 seeds: {to3}"]
    text = "\n".join(L) + "\n"
    (a.outdir / "selection.md").write_text(text)
    (a.outdir / "selection.json").write_text(json.dumps({"rows": rows, "dn": dn, "S_dn": S_dn, "p0_ok": p0_ok,
                                                          "constraint_ok": ok, "winner": win, "to_3_seeds": to3},
                                                         indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Multi-seed deltas and decision rule of PLAN_v2.md (sec. 5-6), on already computed replicates (no GT read here).

    python3 experiments/backbone_ablation/bb_delta.py dev --arms pointnet_pure,dgcnn_pure,... --ref S --seeds 1234,2345,...
        (part B: dev_eval score_e<epoch>.npz of the runs in experiments/runs/backbone_ablation; --epoch 040; --seeds-of a=s1,s2)
    python3 experiments/backbone_ablation/bb_delta.py matrix --arms factorizedpointnetpure,... --ref factorizeddnrerun --seeds ...
        (part A: replicas_<domain>.npz of bb_compact.py matrix; --ref factorized = the paper's Compact, descriptive;
        --conserve: conservation criterion against the competitors fixed in COMPETITORS)
    python3 experiments/backbone_ablation/bb_delta.py selftest

For arm X, reference R, cell c (domain x reading) and seed s: delta_s = rho_c(X_s) - rho_c(R_s) (estimate, replicate 0)
and, on the SAME per-subject replicates b = 1..B (matrix seeds, the same for all runs), delta_s[b]. Random-effects
model (subjects + seeds): delta_s = Delta + C + E_s, C common to the seeds (common subject sampling),
E_s specific to the seed (seed of the two runs plus the non-common part of the subjects).
  * Delta^ = mean_s delta_s;
  * Var(E): s_p^2 POOLED over the cells and arms of the call (deviations from the cell mean, df = sum n_a - 1);
  * Var(C): c^2 = mean of the covariances between different seeds of the replicates delta_s[b] (>= 0); with a single seed, the
    variance of the replicates;
  * SE^2 = s_p^2 / n + c^2; 90% t CI with df = sum over the arms of (n_a - 1) (the cells do not count: they are correlated).
Outcomes (sec. 6): ``equivalente`` = 90% CI inside [-MARGIN, +MARGIN]; ``diverso oltre il margine`` = 90% CI entirely beyond
+MARGIN or entirely below -MARGIN; otherwise ``inconclusive`` (a possible and declared outcome). Interchangeable arm =
equivalent in ALL primary cells (intersection-union); the claim requires BOTH primary arms (PRIMARY_ARMS).
Conservation (part A, ``--conserve``): for each primary cell, the class of the 90% CI of (arm - fixed competitor)
(> 0, < 0, contains 0), with the same procedure, must be that of the REFERENCE (``--ref``: DiffusionNet
rerun, 6 seeds, same hardware); the paper's Compact is descriptive only. Part B (``dev``): EXPLORATORY, estimates and
90% CI without verdict (PLAN_v2.md sec. 3).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
MARGIN = 0.05            # fixed on 24 October (PLAN_v2.md sec. 6), before any result
PRIMARY_DOMAINS = ("hifi3d", "facescape", "faceverse")
READINGS = {"fr": "form_cal", "sr": "shape"}
SECONDARY = {"domains": ("faceverse_neutral", "famos"), "readings": {"fr": "form"}}
PRIMARY_ARMS = {"dev": ("pointnet_pure", "dgcnn_pure"), "matrix": ("factorizedpointnetpure", "factorizeddgcnnpure")}
# non-oracle competitors fixed by the paper's matrix (the best per cell, for Compact s1234 and s2345; for
# HIFI3D FR also FLAME 2023 vB identity mesh, the comparison discussed in the text)
COMPETITORS = {("hifi3d", "fr"): ("flame2023_vb_comp", "flame2023_vb_fr"), ("hifi3d", "sr"): ("plugin:realy|mm",),
               ("facescape", "fr"): ("gnm_vb_comp",), ("facescape", "sr"): ("gnm_vb_sr",),
               ("faceverse", "fr"): ("gnm_vb_comp",), ("faceverse", "sr"): ("gnm_vb_sr",)}


def stats_of(D: dict) -> dict:
    """D {(arm, cell): [seeds, 1 + B]} -> {(arm, cell): row}; s_p^2 and df pooled over D. A cell with a
    non-finite estimate (collapsed arm, undefined metric) leaves the pool and the df; its row has the ``causa``."""
    ok = {k: d for k, d in D.items() if np.isfinite(d[:, 0]).all()}
    ss = sum(float(((d[:, 0] - d[:, 0].mean()) ** 2).sum()) for d in ok.values())
    dfc = sum(d.shape[0] - 1 for d in ok.values())
    sp2 = ss / dfc if dfc else np.nan
    n_arm = {}
    for (a, _), d in ok.items():
        n_arm[a] = d.shape[0]
    df = sum(n - 1 for n in n_arm.values())
    out = {}
    for k, d in D.items():
        n = d.shape[0]
        if k not in ok:
            out[k] = {"delta": np.nan, "n_seeds": n, "per_seed": ";".join(f"{x:+.4f}" for x in d[:, 0]), "s_p": np.nan,
                      "c": np.nan, "se": np.nan, "gl": df, "ic90_lo": np.nan, "ic90_hi": np.nan,
                      "causa": f"non-finite estimate in {int((~np.isfinite(d[:, 0])).sum())}/{n} seeds: out of the s_p^2 pool"}
            continue
        R = d[:, 1:][:, np.isfinite(d[:, 1:]).all(axis=0)]
        if n > 1:
            C = np.cov(R)
            c2 = max(0.0, float(C[~np.eye(n, dtype=bool)].mean()))
        else:
            c2 = float(R.var(ddof=1))
        est = float(d[:, 0].mean())
        se = float(np.sqrt(sp2 / n + c2))
        h = float(stats.t.ppf(0.95, df)) * se if df > 0 else np.inf
        out[k] = {"delta": est, "n_seeds": n, "per_seed": ";".join(f"{x:+.4f}" for x in d[:, 0]), "s_p": np.sqrt(sp2),
                  "c": np.sqrt(c2), "se": se, "gl": df, "ic90_lo": est - h, "ic90_hi": est + h}
    return out


def verdict(r: dict) -> str:
    if -MARGIN <= r["ic90_lo"] and r["ic90_hi"] <= MARGIN:
        return "equivalente"
    if r["ic90_lo"] > MARGIN or r["ic90_hi"] < -MARGIN:
        return "diverso oltre il margine"
    return "inconclusive"


def side(r: dict) -> str:
    return "> 0" if r["ic90_lo"] > 0 else "< 0" if r["ic90_hi"] < 0 else "contiene 0"


def compare(get, arms: list, ref: str, seeds: dict, cells: list, kind: str = "dev", verdicts: bool = True) -> list:
    """get(arm, seed, cell) -> replicates [1 + B]; seeds {arm: [seeds]}; rows per cell and verdict per arm."""
    D = {(a, c): np.stack([get(a, s, c) - get(ref, s, c) for s in seeds[a]]) for a in arms for c in cells}
    S = stats_of(D)
    rows, arm_ok = [], {}
    for a in arms:
        prim = []
        for c in cells:
            r = {"braccio": a, "riferimento": ref, "dominio": c[0], "gt": c[1], "colonna": c[2],
                 "primary": c in PRIMARY, **S[(a, c)]}
            r["verdict"] = verdict(r) if verdicts else "descriptive"
            rows.append(r)
            if r["primary"]:
                prim.append(r["verdict"])
        arm_ok[a] = bool(prim) and all(v == "equivalente" for v in prim)
        if not verdicts:
            continue
        rows.append({"braccio": a, "riferimento": ref, "dominio": "*", "gt": "*", "colonna": "*", "primary": True,
                     "n_seeds": len(seeds[a]), "verdict": "intercambiabile" if arm_ok[a] else "non dimostrato",
                     "per_seed": f"{sum(v == 'equivalente' for v in prim)}/{len(prim)} equivalenti"})
    prim_arms = [a for a in PRIMARY_ARMS[kind] if a in arm_ok]
    if prim_arms and verdicts:
        rows.append({"braccio": "TESI", "riferimento": ref, "dominio": "*", "gt": "*", "colonna": "*", "primary": True,
                     "verdict": "encoder intercambiabile" if len(prim_arms) == len(PRIMARY_ARMS[kind]) and
                     all(arm_ok[a] for a in prim_arms) else "non dimostrata", "per_seed": ",".join(prim_arms)})
    return rows


def conserve(get, get_comp, arms: list, paper: str, seeds: dict, paper_seeds: list,
             domains: tuple = PRIMARY_DOMAINS) -> list:
    """Class of the 90% CI of (arm - competitor) against that of the reference ``paper`` (the DiffusionNet
    rerun, PLAN_v2.md sec. 5), per primary cell."""
    rows = []
    for (v, g), comps in COMPETITORS.items():
        if v not in domains:
            continue
        m = READINGS[g]
        for comp in comps:
            cell = (v, g, m)
            get_c = lambda a, s, c, comp=comp: get(a, s, c) - get_comp(comp, c)     # noqa: E731
            D = {(a, cell): np.stack([get_c(a, s, cell) for s in seeds[a]]) for a in arms}
            D[(paper, cell)] = np.stack([get_c(paper, s, cell) for s in paper_seeds])
            S = stats_of(D)
            ref = side(S[(paper, cell)])
            for a in arms:
                rows.append({"braccio": a, "concorrente": comp, "dominio": v, "gt": g, "colonna": m,
                             "delta": S[(a, cell)]["delta"], "ic90_lo": S[(a, cell)]["ic90_lo"],
                             "ic90_hi": S[(a, cell)]["ic90_hi"], "classe": side(S[(a, cell)]), "classe_riferimento": ref,
                             "conservata": side(S[(a, cell)]) == ref})
    return rows


PRIMARY = [(v, g, m) for v in PRIMARY_DOMAINS for g, m in READINGS.items()]
CELLS = PRIMARY + [(v, g, m) for v in SECONDARY["domains"] for g, m in READINGS.items()] + \
    [(v, g, m) for v in PRIMARY_DOMAINS + SECONDARY["domains"] for g, m in SECONDARY["readings"].items()]


def run_name(arm: str, seed: int) -> str:
    return arm if seed == 1234 else f"{arm}_s{seed}"


def dev_getter(root: Path, epoch: str):
    cache = {}

    def get(arm, seed, cell):
        f = root / run_name(arm, seed) / "dev_eval" / f"score_e{epoch}.npz"
        if f not in cache:
            cache[f] = np.load(f)
        z = cache[f]
        v, g, m = cell
        cols, gts = [str(x) for x in z["cols"]], [str(x) for x in z["gts"]]
        return z[f"V_{v}"][:, gts.index(g), cols.index(m)].astype(np.float64)
    return get


def matrix_getter(root: Path):
    """(get of the models per seed, get of the competitors) from the replicates of bb_compact.py matrix."""
    cache = {}

    def load(v):
        f = root / f"replicas_{v}.npz"
        if f not in cache:
            cache[f] = np.load(f)
        return cache[f]

    def get(arm, seed, cell):
        v, g, m = cell
        return load(v)[f"{g}|{arm}_s{seed}|{m}"].astype(np.float64)

    def get_comp(comp, cell):
        v, g, _ = cell
        return load(v)[f"{g}|{comp}"].astype(np.float64)
    return get, get_comp


def write(rows: list, out: str) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if "concorrente" in r:
            print(f"  conservation {r['braccio']:24s} - {r['concorrente']:18s} {r['dominio']:10s} {r['gt']}: "
                  f"{r['delta']:+.4f} CI90 [{r['ic90_lo']:+.4f}, {r['ic90_hi']:+.4f}] {r['classe']} (reference "
                  f"{r['classe_riferimento']}) {'OK' if r['conservata'] else 'NOT CONSERVED'}")
        elif r["dominio"] == "*":
            print(f"{r['braccio']} - {r['riferimento']}: {r['verdict']} ({r['per_seed']})")
        else:
            print(f"  {r['braccio']:24s} {r['dominio']:17s} {r['gt']} {r['colonna']:8s} {'P' if r['primary'] else 's'} "
                  f"{r['delta']:+.4f} CI90 [{r['ic90_lo']:+.4f}, {r['ic90_hi']:+.4f}] (n {r['n_seeds']}, s_p "
                  f"{r['s_p']:.4f}, c {r['c']:.4f}, df {r['gl']}) {r['verdict']} [{r['per_seed']}]")


def selftest() -> None:
    """Fake data with a known effect (simulation model, bb_seedsim.py): alias (X = R) -> delta 0 and CI [0, 0];
    Delta 0 with little noise -> equivalent and claim shown; +0.10 -> different beyond the margin; disagreeing seeds
    -> wider CI and inconclusive; conservation: same class as the paper."""
    B = 1000
    rng = np.random.default_rng(0)
    base = {(s, c): 0.6 + 0.02 * rng.standard_normal(B + 1) for s in range(1, 7) for c in CELLS}
    shift = {"pointnet_pure": 0.0, "dgcnn_pure": 0.0, "far": 0.10, "split": 0.0}
    noise = {"pointnet_pure": 0.002, "dgcnn_pure": 0.002, "far": 0.002, "split": 0.0}
    seed_off = {"split": {1: -0.08, 2: 0.0, 3: 0.08, 4: -0.08, 5: 0.0, 6: 0.08}}

    def get(arm, seed, cell):
        if arm in ("R", "alias"):
            return base[(seed, cell)]
        z = np.random.default_rng(1000 * seed + CELLS.index(cell)).standard_normal(B + 1)
        return base[(seed, cell)] + shift[arm] + seed_off.get(arm, {}).get(seed, 0.0) + noise[arm] * z
    sd = {a: list(range(1, 7)) for a in ("alias", "pointnet_pure", "dgcnn_pure", "far", "split")}
    rows = compare(get, ["alias"], "R", sd, CELLS)
    al = [r for r in rows if r["dominio"] != "*"]
    assert all(r["delta"] == 0 and r["ic90_lo"] == r["ic90_hi"] == 0 for r in al), al[0]
    by = {(r["braccio"], r["dominio"]): r for r in compare(get, ["pointnet_pure", "dgcnn_pure"], "R", sd, CELLS)}
    assert by[("TESI", "*")]["verdict"] == "encoder intercambiabile", by[("TESI", "*")]
    far = {(r["braccio"], r["dominio"]): r for r in compare(get, ["far"], "R", sd, CELLS)}
    assert far[("far", "hifi3d")]["verdict"] == "diverso oltre il margine"
    sp = {(r["braccio"], r["dominio"]): r for r in compare(get, ["split"], "R", sd, CELLS)}[("split", "hifi3d")]
    assert abs(sp["delta"]) < 1e-12 and sp["verdict"] == "inconclusive", sp
    comp = {c: 0.5 + 0.02 * rng.standard_normal(B + 1) for c in CELLS}
    cons = conserve(lambda a, s, c: get(a if a != "paper" else "R", s, c), lambda k, c: comp[c],
                    ["pointnet_pure", "far"], "paper", sd, [1, 2])
    ok = {r["braccio"]: r["conservata"] for r in cons if r["dominio"] == "hifi3d"}
    assert ok["pointnet_pure"] and all(r["classe_riferimento"] == "> 0" for r in cons), cons[0]
    print(f"selftest OK: alias delta 0 and CI [0, 0] in {len(al)} cells; Delta 0 -> claim shown (2 arms x 6 cells); "
          f"+0.10 -> different beyond the margin; disagreeing seeds (+-0.08) -> CI90 [{sp['ic90_lo']:+.3f}, "
          f"{sp['ic90_hi']:+.3f}] inconclusive; conservation: reference class kept")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("dev", "matrix"):
        q = sp.add_parser(name)
        q.add_argument("--arms", required=True)
        q.add_argument("--ref", required=True)
        q.add_argument("--seeds", required=True, help="default seeds of every arm, comma-separated")
        q.add_argument("--seeds-of", action="append", default=[], help="arm=s1,s2: seeds of one arm")
        q.add_argument("--out", default="")
        if name == "dev":
            q.add_argument("--root", type=Path, default=REPO / "experiments/runs/backbone_ablation")
            q.add_argument("--epoch", default="040")
            q.add_argument("--domains", default=",".join(PRIMARY_DOMAINS + ("faceverse_neutral",)))
        else:
            q.add_argument("--root", type=Path, default=REPO / "experiments/runs/evidence/backbone_ablation/compact/matrix")
            q.add_argument("--domains", default=",".join(PRIMARY_DOMAINS + SECONDARY["domains"]))
            q.add_argument("--conserve", action="store_true", help="conservation criterion against COMPETITORS")
    sp.add_parser("selftest")
    a = p.parse_args()
    if a.cmd == "selftest":
        selftest()
        return
    arms = a.arms.split(",")
    seeds = {x: [int(s) for s in a.seeds.split(",")] for x in arms + [a.ref]}
    for x in a.seeds_of:
        k, v = x.split("=")
        seeds[k] = [int(s) for s in v.split(",")]
    if a.cmd == "dev":
        get = dev_getter(a.root, a.epoch)
    else:
        get, get_comp = matrix_getter(a.root)
    cells = [c for c in CELLS if c[0] in a.domains.split(",")]
    rows = compare(get, arms, a.ref, seeds, cells, a.cmd, verdicts=a.cmd == "matrix")    # part B: exploratory
    if a.cmd == "matrix" and a.conserve:
        rows += conserve(get, get_comp, arms, a.ref, seeds, seeds[a.ref], tuple(a.domains.split(",")))
    write(rows, a.out)


if __name__ == "__main__":
    main()

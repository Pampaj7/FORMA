#!/usr/bin/env python3
"""RESULTS_partA_20261027.md sec. 5-6: bb_seedsim with ARMS = 1 (N = 3, delta 0.05) and robustness of the s_p pool on
FaceScape from the per_seed of partA/bb_delta_matrix.csv. From the repo root: v3_work/unified_gt/run.sh <this file>"""
import sys, csv
import numpy as np
from scipy import stats
sys.path.insert(0, "experiments/backbone_ablation")
import bb_seedsim as S
S.ARMS = 1
z = np.zeros((1, S.CELLS))
for lab, sr in (("PLAN parameters", S.SIGMA_RUN), ("tau = observed s_p 0.0337", None)):
    if sr is None:
        sr = np.sqrt((0.0337**2 - (1 - S.R) * S.SIGMA_SUBJ**2) / 2)
    S.SIGMA_RUN = sr
    tau = np.sqrt(2 * sr**2 + (1 - S.R) * S.SIGMA_SUBJ**2)
    rng = np.random.default_rng(S.SEED)
    e = S.simulate(0.05, 3, rng, False, z)
    print(f"ARMS=1 N=3 delta 0.05, {lab}: tau {tau:.4f}, P(cell eq | D=0) {e.mean():.3f}, P(6/6 eq, indep. cells) {e.all(axis=(1,2)).mean():.3f}")
# point 5: pool over the primary cells only, and variance of the FaceScape cell alone
R = [r for r in csv.DictReader(open("experiments/runs/evidence/backbone_ablation/compact/partA/bb_delta_matrix.csv")) if r["primary"] == "True" and r["dominio"] != "*" and not r["concorrente"]]
d = {(r["dominio"], r["gt"]): np.array([float(x) for x in r["per_seed"].split(";")]) for r in R}
c = {(r["dominio"], r["gt"]): float(r["c"]) for r in R}
sp_prim = np.sqrt(np.mean([v.var(ddof=1) for v in d.values()]))
t = stats.t.ppf(0.95, 2)
print(f"s_p primary only {sp_prim:.4f}")
for k in (("facescape", "fr"), ("facescape", "sr")):
    for lab, sp in (("primary pool", sp_prim), ("cell alone", d[k].std(ddof=1))):
        se = np.sqrt(sp**2 / 3 + c[k]**2)
        print(f"{k} {lab}: s_p {sp:.4f} Delta {d[k].mean():+.4f} CI90 [{d[k].mean()-t*se:+.4f}, {d[k].mean()+t*se:+.4f}]")

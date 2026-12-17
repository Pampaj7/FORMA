#!/usr/bin/env python3
"""Number of seeds (PLAN_v2.md sec. 6): simulation of the FULL PROCEDURE of bb_delta.py on the two primary arms.

    experiments/run.sh experiments/backbone_ablation/bb_seedsim.py [--out <csv>]

Model of the per-seed delta in a cell: delta_s = Delta + c Z_c + tau Z_s, with
  * tau^2 = 2 sigma_run^2 + (1 - r) sigma_subj^2 (seed-specific part: seed of the two runs + sampling of the
    subjects not shared across seeds);
  * c^2 = r sigma_subj^2 (sampling of the subjects shared by all seeds: does not shrink with seeds).
Parameters from the v1 runs already seen (section 8 of the PLAN; for planning only): sigma_run 0.0118 (18 seed pairs, table
of sec. 6), sigma_subj 0.0177 and r 0.12 (dev replicates of dgcnn - S at e012, 6 primary cells). Procedure (bb_delta.py):
Delta^ = mean over seeds; s_p^2 of the part pooled over arms and cells; SE^2 = s_p^2 / n + c^2; 90% t CI with
df = arms x (n - 1) (cells do not count: they are correlated); equivalent = CI within +-delta. Outputs: for (delta, n)
P(cell equivalent | Delta = 0), P(the two arms interchangeable | Delta = 0, independent cells and, as a limit,
perfectly correlated within the arm), P(cell equivalent | Delta = delta) (error at the boundary) and P(arm declared
interchangeable | one cell at Delta = delta, the others at 0).
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy import stats

SIGMA_RUN, SIGMA_SUBJ, R = 0.0118, 0.0177, 0.12
ARMS, CELLS, N_SIM, SEED = 2, 6, 20_000, 20261024


def simulate(delta: float, n: int, rng: np.random.Generator, corr: bool, shift: np.ndarray) -> np.ndarray:
    """-> equivalences [N_SIM, ARMS, CELLS] with the true Delta ``shift`` [ARMS, CELLS]."""
    tau, c = np.sqrt(2 * SIGMA_RUN ** 2 + (1 - R) * SIGMA_SUBJ ** 2), np.sqrt(R) * SIGMA_SUBJ
    zc = rng.standard_normal((N_SIM, ARMS, 1 if corr else CELLS))
    zs = rng.standard_normal((N_SIM, ARMS, 1 if corr else CELLS, n))
    d = shift[None, :, :, None] + c * zc[..., None] + tau * zs                 # [sim, arms, cells, seeds]
    est = d.mean(-1)
    sp2 = d.var(-1, ddof=1).mean(axis=(1, 2))                                  # pool over arms and cells
    se = np.sqrt(sp2[:, None, None] / n + c ** 2)
    h = stats.t.ppf(0.95, ARMS * (n - 1)) * se
    return (est - h >= -delta) & (est + h <= delta)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    a = p.parse_args()
    rng = np.random.default_rng(SEED)
    rows = []
    zero = np.zeros((ARMS, CELLS))
    for delta in (0.03, 0.04, 0.05):
        for n in (2, 3, 4, 5, 6, 8, 10, 15, 20):
            e0 = simulate(delta, n, rng, False, zero)
            ec = simulate(delta, n, rng, True, zero)
            one = zero.copy()
            one[0, 0] = delta
            e1 = simulate(delta, n, rng, False, one)
            rows.append({"delta": delta, "seeds": n, "p_cell_eq_D0": e0.mean(),
                         "p_congiunta_D0_indip": e0.all(axis=(1, 2)).mean(),
                         "p_congiunta_D0_corr": ec.all(axis=(1, 2)).mean(),
                         "p_cell_eq_al_confine": e1[:, 0, 0].mean(),
                         "p_braccio_eq_con_una_cell_al_confine": e1[:, 0].all(axis=1).mean()})  # P(the arm is equivalent | one cell at the boundary)
            r = rows[-1]
            print(f"delta {delta:.2f} seeds {n:2d}: cell eq. (D=0) {r['p_cell_eq_D0']:.3f}; joint 2 arms x 6 cells "
                  f"{r['p_congiunta_D0_indip']:.3f} (indep.) - {r['p_congiunta_D0_corr']:.3f} (corr.); error at the boundary "
                  f"for the cell {r['p_cell_eq_al_confine']:.3f}, for the arm {r['p_braccio_eq_con_una_cell_al_confine']:.3f}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()

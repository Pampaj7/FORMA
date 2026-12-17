"""Adaptable protocol (few-shot): shared part. Rules in ``experiments/runs/evidence/few_shot/RULES.md`` (written before
the numbers); here only the constants that translate them, the draws and the paths.

Question: whoever has their own dataset devotes k labelled identities (GT FR / SR) to the adaptation; with how many k does our
adapted metric (R6 head on frozen encoder) rank the REMAINING identities better than the competitors, if they too
use the same k identities to choose the configuration?

  * Domains (``DOMAINS``): HIFI3D, FaceScape dev, FaceVerse with expressions, FaceVerse neutral (the 100 evaluated subjects
    of the matrix x 5 topologies without crop); FaMoS TEST (15 subjects, 150 raw scans of ``external_famos_id``) only
    for identity recognition.
  * Draws (``drawn``): per domain and repetition q a permutation of the sorted subjects,
    ``default_rng(SeedSequence([SEED, j_domain, q]))``; adaptation = the first k (nested in k), test = the rest.
  * Grid of the competitors (``GRID``): the variants of the same family already in the matrix, no internal numeric
    parameter (``experiments/robustness_hyperparameters/`` does not exist as of 13 October 2026).

No Ava-256 file read (the 56 calibration subjects stay with R6).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
for _p in (EXPERIMENTS / "diagnostics", EXPERIMENTS / "full_matrix", EXPERIMENTS / "competitors" / "protocols", EXPERIMENTS / "external_famos_id",
           EXPERIMENTS / "famos", EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EVID = EXPERIMENTS / "runs" / "evidence" / "few_shot"            # RULES.md, results, checks (csv / json / md in git)
WORK = EXPERIMENTS / "runs" / "few_shot"                         # heads, NoW distances, replicates (npz outside git)
HEADS = WORK / "heads"
NOW_WORK = WORK / "now_det"

DOMAINS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")      # matrix, 100 subjects
FAMOS = "famos"
DOMAIN_INDEX = {d: k for k, d in enumerate(DOMAINS + (FAMOS,))}         # j_domain of the seed of the draws
NAMES = {"hifi3d": "HIFI3D", "facescape": "FaceScape dev", "faceverse": "FaceVerse with expressions",
         "faceverse_neutral": "FaceVerse neutral", "famos": "FaMoS TEST (recognition)"}
TARGET = {"hifi3d": "hifi3d", "facescape": "facescape", "faceverse": "faceverse", "faceverse_neutral": "faceverse",
          "famos": "famos"}                                              # generator excluded from the sources (LOGO)
N_SUBJ = {d: 100 for d in DOMAINS} | {FAMOS: 15}
KS = (5, 10, 20, 50)
KS_FAMOS = (5, 10)
R_DRAWS = 5
SEED = 20261127
ARMS = ("factorized_s1234", "factorized_s2345")
ARM_NAMES = {"factorized_s1234": "s1234", "factorized_s2345": "s2345"}
R_HEAD, LAM_HEAD = 64, 1e-6                              # R6 configuration (d3_e2_heads.csv, joint)
NODE_HEAD = "<host>"                                # node of D3 e2, D5 and R6
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")
GTS = ("fr", "sr")
N_BOOT = 1000
BOOT_SEED = {"hifi3d": 990708, "facescape": 796786, "faceverse": 271049, "faceverse_neutral": 271049}  # T1 seeds
FAMOS_BOOT_SEED = 1234                                   # famos_eval.bootstrap_counts(15, 1000, 1234), like ei.py
NOW_TOL_MM = 1e-4                                        # ei.TOL["now_mm"]

# grid of the competitors: family -> [(configuration, column, declared GTs)] in tie order
GRID = {
    "icp": [("mm", "mm_rigid_icp_chamfer", GTS), ("cs", "cs_rigid_icp_chamfer", GTS)],
    "now_det": [("metrical", "now_det:now_metrical", GTS), ("originale", "now_det:now_original", GTS)],
    "fit_vb": [(f"{m}|{r}", f"{m}_vb_{r}", g) for m in ("gnm", "flame2023")
               for r, g in (("coef", GTS), ("fr", ("fr",)), ("sr", ("sr",)), ("comp", ("fr",)))],
}
# descriptive only (outside the overtaking k and the best one): NoW with the EXACT landmarks of the matrix, which a user does not have
GRID_DESC = {"now_esatti": [("metrical", "plugin:now_metrical|mm", GTS), ("originale", "plugin:now_original|mm", GTS)]}
GRID_ALL = {**GRID, **GRID_DESC}
FAMILY_NAMES = {"icp": "ICP + Chamfer", "now_det": "NoW with the detector", "fit_vb": "fit 3DMM vB",
                "now_esatti": "NoW with the exact landmarks (descriptive)"}
GRID_FAMOS = {
    "icp": [("mm", "icp|mm"), ("cs", "icp|cs")],
    "now_det": [("metrical", "now_metrical|mm"), ("originale", "now_original|mm")],
}
FAMOS_METRICS = ("rank1", "mAP", "AUC", "EER")
FAMOS_MAIN = "mAP"


def configs(family: str, gt: str) -> list[tuple[str, str]]:
    """[(configuration, column)] of the family with a declared reading for the GT."""
    return [(c, col) for c, col, g in GRID_ALL[family] if gt in g]


# ------------------------------------------------------------------------------------------ draws

def ks_of(domain: str) -> tuple[int, ...]:
    return KS_FAMOS if domain == FAMOS else KS


def permutation(domain: str, q: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, DOMAIN_INDEX[domain], q]))
    return rng.permutation(N_SUBJ[domain])


def drawn(domain: str, k: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    """(adaptation, test): indices of the sorted subjects; adaptation = the first k of the permutation (domain, q)."""
    p = permutation(domain, q)
    return np.sort(p[:k]), np.sort(p[k:])


def check_draws() -> dict:
    """Disjoint, complete draws, nested in k, exact k."""
    out = {}
    for d in DOMAINS + (FAMOS,):
        for q in range(R_DRAWS):
            prev = np.zeros(0, dtype=int)
            for k in ks_of(d):
                a, t = drawn(d, k, q)
                if len(a) != k or np.intersect1d(a, t).size or len(a) + len(t) != N_SUBJ[d] or not np.isin(prev, a).all():
                    raise SystemExit(f"invalid draw: {d} k={k} q={q}")
                prev = a
        out[d] = {"n": N_SUBJ[d], "ks": list(ks_of(d)), "draws": R_DRAWS,
                  "seed": f"SeedSequence([{SEED}, {DOMAIN_INDEX[d]}, q]).permutation({N_SUBJ[d]})"}
    return {"domains": out, "pass": True}


def draws_record(subjects: dict) -> dict:
    """{domain: {q: subjects in the order of the permutation}}: the first k are the adaptation of (domain, k, q)."""
    return {d: {"seed": f"SeedSequence([{SEED}, {DOMAIN_INDEX[d]}, q]).permutation({N_SUBJ[d]})",
                "permutations": {str(q): [subjects[d][i] for i in permutation(d, q)] for q in range(R_DRAWS)}}
            for d in subjects}


# ------------------------------------------------------------------------------------------ heads

def head_path(arm: str, domain: str, k: int, q: int) -> Path:
    """Adapted head; k = 0: the sources only (one per arm and excluded generator, q = 0)."""
    if k == 0:
        return HEADS / f"{arm}__k0__{TARGET[domain]}.npz"
    return HEADS / f"{arm}__{domain}__k{k:02d}__q{q}.npz"


def head_tasks() -> list[tuple]:
    """(arm, domain, k, q) of all the heads; k = 0 one per excluded generator."""
    out = []
    for arm in ARMS:
        for t in ("hifi3d", "facescape", "faceverse", "famos"):
            out.append((arm, t, 0, 0))
        for d in DOMAINS + (FAMOS,):
            out += [(arm, d, k, q) for k in ks_of(d) for q in range(R_DRAWS)]
    return out


# ------------------------------------------------------------------------------------------ outputs

def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)

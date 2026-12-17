"""FORMA-guided fit (POST HOC, side job of the plan of 30/10/2026, part A): paths, pilot identities, judges.

Everything imported from the evaluation chain, nothing rewritten:
  * vB fit of GNM Head on HIFI3D: ``bp`` / ``bp_fit_e1`` (region of ``fit.npz``, ``bp.LOOP['gnm']``);
  * canonical reading of the fits (1,478 points, barycentric map ``vidx_gnm``/``bary_gnm`` of the E8 space, ``Canon.to_F``,
    ``rigid_robust`` towards mu, weights W): ``ma_fits.canonical`` with k_can from ``fits/k.json`` (composition);
  * GT: native points of the pool of 500 (``cgt.native_points``) with the chain of ``train_fr_sr._factor_chunk``;
  * teacher: calibrated d_F of FORMA-Open (``fact_paired.distances``, c from ``massive_eval/calib/open.json``).
The judge (GT FR/SR) never enters the loss.

Pilot (sec. A3 of the plan): ``PILOT_N`` identities of the HIFI3D pool with GT, outside the 100 evaluated (``blmm.subjects``) and
the 100 of the template (``blmm.template_subjects``: they contain the 12 configuration ones of the competitors,
``gp_common.PILOT_SUBJECTS``, and the 10 of the vB pilot, ``bp.PILOT_SUBJECTS``); order = permutation
``rng(PILOT_SEED)`` of the sorted candidates, the first ``PILOT_N`` with a valid vB fit are kept (rule declared beforehand).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
for _p in ("experiments/baselines_param", "experiments/baselines_mm", "experiments/mm_agreement", "v3_work/canonical_gt", "v3_work/unified_gt", "v3_work/trainer/tools",
           "experiments/zs3dmm", "v2_work/genflame", "."):
    if str(REPO / _p) not in sys.path:
        sys.path.append(str(REPO / _p))

WORK = EXPERIMENTS / "runs" / "guided_fit"                  # per-subject data, outside git
VIEW, MODEL = "hifi3d", "gnm"
PILOT_SEED, PILOT_N = 20261030, 40
N_CONTROL = 10                                      # evaluated originals refitted: only a determinism check of vB
OPEN_CAL = REPO / "experiments/runs/evidence/massive_eval/calib/open.json"
OPEN_EMB = (REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi/data_328f2bfc1a/"
            "scale_v3factorizedmassopenfulle230_embed/zs_zeroshot/embeddings.npz")
K_JSON = REPO / "experiments/runs/evidence/posthoc/mm_agreement/fits/k.json"
SPEARMAN_CSV = REPO / "experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_appendix/spearman.csv"
HUBER_DELTA = 1.0                                   # mm (A4)


def pilot_candidates() -> list[str]:
    """Pilot candidates in the declared order (permutation ``rng(PILOT_SEED)`` of the sorted candidates)."""
    import blmm
    pool = sorted({p.name.split("_GTready_")[0] for p in blmm.VIEWS[VIEW]["template_dir"].glob("id*_GTready_original.npz")})
    cand = sorted(set(pool) - set(blmm.subjects(VIEW)) - set(blmm.template_subjects(VIEW)))
    return [cand[k] for k in np.random.default_rng(PILOT_SEED).permutation(len(cand))]


def control_subjects() -> list[str]:
    import blmm
    return blmm.subjects(VIEW)[:N_CONTROL]


def k_can() -> float:
    return float(json.loads(K_JSON.read_text())[MODEL]["k_canonica"])


# ------------------------------------------------------------------------------------------------ judges

class Judge:
    """GT (HIFI3D pool) and canonical reading of the GNM fits, with the functions of the chain."""

    def __init__(self):
        import cgt
        import ma_fits as mf
        import bp_paired_e2 as bpe2
        self.cn = cgt.Canon()
        self.fmod = mf.full_model(MODEL)
        self.used = bpe2.fit_context(VIEW, MODEL)["used"]
        self.k = k_can()
        self._nat = None
        # canonical points with all three vertices of the map inside the fit region (as in ma_fits.py:122-123): 1,373 of 1,478 on
        # HIFI3D; the others are extrapolated from the model prior
        self.inside = np.isin(self.cn.sp.z[f"vidx_{self.fmod['dom']}"], self.fmod["reg"][self.used]).all(1)

    def fits(self, beta: np.ndarray) -> dict:
        """``ma_fits.canonical``: fr, comp, dp (n, n), S (n,), and the aligned points ``a`` (n, 1478, 3)."""
        import ma_fits as mf
        out = mf.canonical(self.cn, self.fmod, beta, self.used, self.k)
        out["a"] = self.points(beta)
        return out

    def linear(self) -> tuple[np.ndarray, np.ndarray]:
        """(M0 (1478, 3), Bm (k, 1478, 3)) in the GNM data frame: canonical points = M0 + beta @ Bm."""
        return self.cn.sp.linear(self.fmod["dom"], {"V": self.fmod["V"], "basis": self.fmod["B"]})

    def points(self, beta: np.ndarray) -> np.ndarray:
        M0, Bm = self.linear()
        return self.cn.rigid_robust(self.cn.to_F(MODEL, M0[None] + np.einsum("nk,kvd->nvd", beta, Bm)))["a"]

    def gt(self, ids: list[str]) -> dict:
        """GT of the pool subjects ``ids``: a (robust rigid), FR (mm), SR (d_P), S (mm), as in train_fr_sr."""
        import cgt
        if self._nat is None:
            self._nat = cgt.native_points(VIEW, self.cn)
        pos = {s: k for k, s in enumerate(self._nat["ids"])}
        X = self.cn.to_F(self._nat["domain"], self._nat["P"][[pos[s] for s in ids]])
        a = self.cn.rigid_robust(X)["a"]
        S, c = self.cn.centroid_size(a), self.cn.centroid(a)
        z = (a - c[:, None]) / S[:, None, None]
        return {"a": a, "fr": self.cn.distances(a), "sr": self.cn.distances(z), "S": S}


def teacher(Z: np.ndarray, ckpt: Path) -> dict:
    """Calibrated d_F (mm) and d_P of FORMA-Open between the rows of Z: ``fact_paired.distances`` with (c, c_LS) from open.json."""
    import fact_paired as fp
    cal = json.loads(OPEN_CAL.read_text())
    n = len(Z)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    d = fp.distances(np.asarray(Z, np.float64), i, j, ckpt, (cal["c_median"], cal["c_ls"]))
    return {"dF": d["form_cal"].reshape(n, n), "dP": d["shape"].reshape(n, n), "c": float(cal["c_median"])}


def load_embeddings(path: Path, keys: list[tuple[str, str]]) -> tuple[np.ndarray, Path]:
    with np.load(path, allow_pickle=True) as z:
        pos = {(str(s), str(t)): k for k, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
        return np.asarray(z["Z"], np.float64)[[pos[k] for k in keys]], Path(str(z["checkpoint"]))


# ------------------------------------------------------------------------------------------------ metrics

def upper(D: np.ndarray) -> np.ndarray:
    return D[np.triu_indices(len(D), 1)]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pointwise Spearman = ``fact_paired._rep`` with weights 1 (average ranks, Pearson)."""
    from scipy.stats import rankdata
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def slope0(x: np.ndarray, y: np.ndarray) -> float:
    """LS slope through the origin of y (fit) on x (true)."""
    return float(x @ y / (x @ x))


def metrics(fit: dict, gt: dict, W: np.ndarray) -> dict:
    """A6 metrics of a set of fits against the GT of the same subjects (same order); W normalized area weights.
    Per-identity error = FR between the fit and its true face (both robust rigid towards mu)."""
    fr, frc, dp = upper(fit["fr"]), upper(fit["comp"]), upper(fit["dp"])
    FR, SR = upper(gt["fr"]), upper(gt["sr"])
    e = np.sqrt(np.einsum("v,nv->n", W, ((fit["a"] - gt["a"]) ** 2).sum(-1)))
    return {"rho_fr": spearman(fr, FR), "rho_fr_comp": spearman(frc, FR), "rho_sr": spearman(dp, SR),
            "mdae_mm": float(np.median(np.abs(fr - FR))), "bias_mm": float(np.median(fr - FR)),
            "mdae_comp_mm": float(np.median(np.abs(frc - FR))),
            "r_shape": float(np.median(dp / SR)), "slope_shape": slope0(SR, dp),
            "r_size": float(np.median(fit["S"] / gt["S"])), "slope_size": slope0(gt["S"], fit["S"]),
            "err_id_median_mm": float(np.median(e)), "n_id": int(len(e)), "n_pairs": int(len(FR))}



EXTRAP_FLAG = 0.084          # extrapolated share of the displacement above twice the area share (4.19% on HIFI3D)


def extrap_share(a_c: np.ndarray, a_vb: np.ndarray, W: np.ndarray, inside: np.ndarray) -> dict:
    """Share of the displacement from the vB fits that falls on the extrapolated points: sum_out W ||a_C - a_vB||^2 / sum W ||.||^2,
    on the set (sum over identities) and per identity; flag if the set exceeds ``EXTRAP_FLAG``."""
    d2 = W[None] * ((a_c - a_vb) ** 2).sum(-1)                     # (n, v)
    per = d2[:, ~inside].sum(1) / np.maximum(d2.sum(1), 1e-300)
    pooled = float(d2[:, ~inside].sum() / max(d2.sum(), 1e-300))
    return {"quota_insieme": pooled, "quota_mediana_identita": float(np.median(per)),
            "frac_identita_oltre_soglia": float((per > EXTRAP_FLAG).mean()), "quota_area": float(W[~inside].sum()),
            "soglia": EXTRAP_FLAG, "flag": pooled > EXTRAP_FLAG}


def metrics_inside(fit: dict, gt: dict, W: np.ndarray, inside: np.ndarray) -> dict:
    """Secondary judge on the covered points only: same aligned points (robust rigid on the 1,478), W restricted to the
    covered points and renormalized; rho_FR, MdAE and per-identity error."""
    Wi = np.where(inside, W, 0.0)
    Wi = Wi / Wi.sum()
    sq = np.sqrt(Wi)[None, :, None]

    def dist(a):
        S = (sq * a).reshape(len(a), -1)
        G = (S ** 2).sum(1)[:, None] + (S ** 2).sum(1)[None] - 2.0 * S @ S.T
        return np.sqrt(np.clip(G, 0.0, None))

    fr, FR = upper(dist(fit["a"])), upper(dist(gt["a"]))
    e = np.sqrt(np.einsum("v,nv->n", Wi, ((fit["a"] - gt["a"]) ** 2).sum(-1)))
    return {"rho_fr_in": spearman(fr, FR), "mdae_in_mm": float(np.median(np.abs(fr - FR))),
            "err_id_median_in_mm": float(np.median(e)), "n_points": int(inside.sum())}



DOVE_PAIRS, DOVE_SEED = 1000, 20261031


def _wpearson(x: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted Pearson (weights W on the vertices) row by row of x, y (n, v)."""
    xc = x - (x @ W)[:, None]
    yc = y - (y @ W)[:, None]
    return ((xc * yc) @ W) / np.sqrt(((xc * xc) @ W) * ((yc * yc) @ W))


def dove(a_fit: np.ndarray, a_gt: np.ndarray, W: np.ndarray) -> dict:
    """"Where" (A6): (1) on ``DOVE_PAIRS`` pairs (seed ``DOVE_SEED``; all of them if fewer) area-weighted Pearson between the
    per-vertex maps ||a_i,v - a_j,v|| of the fit and the true ones, median; (2) per identity, weighted Pearson between the
    deviation maps ||a_i,v - batch mean_v|| of the fit (mean of the fits) and the true ones (mean of the true faces), median."""
    i, j = np.triu_indices(len(a_fit), 1)
    if len(i) > DOVE_PAIRS:
        k = np.random.default_rng(DOVE_SEED).choice(len(i), DOVE_PAIRS, replace=False)
        i, j = i[k], j[k]
    pm = _wpearson(np.linalg.norm(a_fit[i] - a_fit[j], axis=-1), np.linalg.norm(a_gt[i] - a_gt[j], axis=-1), W)
    dm = _wpearson(np.linalg.norm(a_fit - a_fit.mean(0), axis=-1), np.linalg.norm(a_gt - a_gt.mean(0), axis=-1), W)
    return {"dove_coppie_mediana": float(np.median(pm)), "dove_deviazione_mediana": float(np.median(dm)),
            "dove_n_coppie": int(len(i))}

# ------------------------------------------------------------------------------------------------ provenance

def stamp(strict: bool = True) -> dict:
    """Commit, sha256 of the gf_*.py and of the .sbatch of experiments/guided_fit; ``strict``: refuses to run with uncommitted
    changes in the code of the folder (``git status --porcelain`` on *.py and *.sbatch, untracked included;
    the json/md outputs do not count)."""
    import hashlib
    import subprocess
    import time
    git = ["git", "-C", str(REPO)]
    rel = THIS.relative_to(REPO)
    dirty = subprocess.run(git + ["status", "--porcelain", "--", f"{rel}/*.py", f"{rel}/*.sbatch"], capture_output=True,
                           text=True).stdout.strip()
    if strict and dirty:
        raise SystemExit(f"experiments/guided_fit has uncommitted changes, not running:\n{dirty}")
    head = subprocess.run(git + ["rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    files = sorted(list(THIS.glob("gf_*.py")) + list(THIS.glob("*.sbatch")))
    return {"data": time.strftime("%Y-%m-%d %H:%M"), "commit": head or "?", "pulito": not dirty,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

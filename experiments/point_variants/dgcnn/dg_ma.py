#!/usr/bin/env python3
"""FORMA-DGCNN Compact (and FORMA-DGCNN-Open): absolute agreement in mm (``experiments/mm_agreement/ma.py``, unchanged; POST HOC,
DESCRIPTIVE; ``experiments/point_variants/PREREG_dgcnn_ava.md`` sec. 3.4, ``experiments/massive/PREREG_dgcnn_open_ava.md`` sec. 3). The DGCNN
seeds (``SETS``) are added to the models of ``ma.MODELS`` (Compact s1/s2, Full, Open: they stay, as reproduction check
and comparison):
  * development and FaMoS: registered in the matrix as in ``bb_compact.py rs`` (``bb_compact.register`` inside
    ``cd_eval.setup``: columns of ``fact_paired``, c of the seed's calibration; FaMoS from the latents of
    ``dgcnn/famos.sbatch``); Open: ``register_open`` (dev embeddings of ``open_dgcnn_eval.sbatch`` in the run, c from
    ``calib_e230.json``, latents of ``famos.sbatch open``);
  * Ava-256 (descriptive only): ``ma.ava_view`` + the DGCNN columns from the embeddings of ``ava_embed.py`` (Open:
    ``--open``), same rows and replicates, c of the seed.
Mean of the seeds (``mean.csv``): statistics of ``ma.STATS`` averaged across the seeds replicate by replicate (the replicates of
``ma.run_view``, same rows), for d_F cal. against FR (nocrop and comparison rows) and for the size head; with the
minimum and maximum of the seeds (point).
Checks: ``ma.repro`` for the paper's models (against the sources of ma.py) and rows of the paper's models equal to
``posthoc/mm_agreement`` (agreement, size, deltas; relative gap <= 1e-8, ``TOL_REL`` of ``same_as_paper``, otherwise the run stops without writing: for
the Open model the check of PREREG sec. 3 is ``precheck_open``, Spearman FR and MdAE of massive_open on Ava, exact <= 1e-12); for DGCNN Compact Spearman and CI of
``form_cal`` (FR, nocrop) against ``point_variants/confirm/matrix`` (development), ``posthoc/dgcnn/dev_famos`` (FaMoS) and
``posthoc/dgcnn/ava`` (Ava-256). Outputs (size, agreement, deltas, media, controls, results.md of ma.write_md) in
``experiments/runs/evidence/posthoc/dgcnn/mm`` (Compact) or ``<OPEN_BASE>/mm/<seeds>`` (Open; OPEN_BASE and runs from ``DG_OPEN_*``,
see ava_embed.py; ``--seeds 1234`` = the primary alone, ``1234,2345`` = with the variability seed).
Open on Ava-256 (PREREG sec. 3): a non-finite embedding gives +inf on its rows (d_F, d_P), counted in controls.json
(``non_finiti``), no row removed (``PairInf``: the rank statistics remain defined, the mean ones do not).
Development and FaMoS: a non-finite Open embedding enters the common mask of fm_eval and would change the rows of the paper's
models (rows removed from the mask), hence the identity check stops the run without writing.

    v3_work/unified_gt/run.sh experiments/point_variants/dgcnn/dg_ma.py --workers 16              (ma.sbatch; READS THE GT, also of Ava)
    v3_work/unified_gt/run.sh experiments/point_variants/dgcnn/dg_ma.py --set open --seeds 1234 --workers 16   (open_mm.sbatch)
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[2]
for _p in ("experiments/mm_agreement", "experiments/backbone_ablation", "experiments/cross_discretization"):
    sys.path.insert(0, str(REPO / _p))
import ma  # noqa: E402
import ava_embed as ae  # noqa: E402  (constants only: paths of the Compact and of the Open runs)

EV = REPO / "experiments/runs/evidence"
SEEDS = (1234, 2345, 3456)
SETS = {"compact": {f"factorizeddgcnnpurenative_s{s}": f"DGCNN s{k + 1}" for k, s in enumerate(SEEDS)},
        "open": {f"dgcnnopen_s{s}": f"DGCNN-Open s{k + 1}" for k, s in enumerate(ae.OPEN_RUNS)}}
MEAN = {"compact": "dgcnn_media3", "open": "dgcnnopen_media2"}
OUTS = {"compact": EV / "posthoc/dgcnn/mm", "open": ae.OPEN_BASE / "mm"}      # Open: + /<seeds> in main
# Open: column -> (run, variant of the open_dgcnn_eval.sbatch / famos.sbatch open tag, epoch)
OPEN = {f"dgcnnopen_s{s}": (r, ae.open_variant(s), ae.OPEN_EPOCH) for s, r in ae.OPEN_RUNS.items()}
# fact_paired.FORM_DIR -> subfolder of cpu_embed.VIEWS under <run>/dev_eval_native/embed
OPEN_SUB = {"hifi": "form_hifi", "devfs": "form_devfs", "fv": "form_fv_expr", "fvn": "embed"}
PAPER_MM = EV / "posthoc/mm_agreement"
PAPER_MODELS = tuple(ma.MODELS)                  # the paper's models, before adding DGCNN
TOL = 1e-12
TOL_REL = 1e-8                                  # relative, identity check with the paper's models (same_as_paper)
WORKERS = {"n": 8}                               # for the check before reading (ava_view)
DG: dict = {}                                    # the group in use (main)
SET = {"name": "compact"}
REPD: dict = {}                                  # MdAE delta against massive_open, replicates (Ava)
REP: dict = {}                                   # (domain, reading, set, column) -> replicates (1 + B, STATS)
CHECK = {"famos": EV / "posthoc/dgcnn/dev_famos/matrix/spearman.csv", "ava256": EV / "posthoc/dgcnn/ava/spearman.csv"}
CHECK_DEV = EV / "point_variants/confirm/matrix/spearman.csv"


def open_c(pre: str) -> tuple:
    c = json.loads((OPEN[pre][0] / "dev_eval_native" / f"calib_e{OPEN[pre][2]}.json").read_text())
    return float(c["c_median"]), float(c["c_ls"])


def register_open(fm) -> None:
    """FORMA-DGCNN-Open as ``bb_compact.register``: columns in ``fact_paired.MODELS`` (variant and epoch of ``OPEN``),
    c of the run in ``fact_paired.calibration``, dev embeddings from the run (``open_dgcnn_eval.sbatch``: same views and operators
    as FORMA-Open, FaceVerse without flip), rows in ``fm_eval.METHODS``. FaMoS: latents of ``famos.sbatch open``, found
    by ``fact_paired.famos_frame`` with the same variant."""
    fp = fm.fp
    fp.MODELS += [(m, v, e) for m, (_, v, e) in OPEN.items() if m in DG]
    _calibration, _embeddings = fp.calibration, fp.embeddings
    var = {v: OPEN[m][0] for m, (_, v, _) in OPEN.items() if m in DG}

    def calibration() -> dict:
        return {**_calibration(), **{m: open_c(m) for m in DG}}

    def embeddings(dom: str, v: str, e: str):
        if v not in var:
            return _embeddings(dom, v, e)
        hits = sorted((var[v] / "dev_eval_native/embed" / OPEN_SUB[dom]).glob(
            f"data_*/scale_v3{v}fulle{e}*/zs_zeroshot/embeddings.npz"))
        if len(hits) != 1:
            raise SystemExit(f"{v} {dom}: {len(hits)} embedding in {var[v]}/dev_eval_native/embed")
        return hits[0]

    fp.calibration, fp.embeddings = calibration, embeddings
    for m in DG:                                 # FaMoS: outputs of famos.sbatch open under OPEN_BASE/famos
        tag = f"v3{OPEN[m][1]}e{OPEN[m][2]}"
        fp.FAMOS_SRC[tag] = (ae.OPEN_FAMOS / tag / f"latent_{tag}full_test_view.npz", ae.OPEN_FAMOS / tag / "results.json")
        if not all(x.exists() for x in fp.FAMOS_SRC[tag]):     # famos_frame would silently skip the model
            raise SystemExit(f"{m}: missing {fp.FAMOS_SRC[tag]} (famos.sbatch open)")
    for m, lab in DG.items():
        fm.METHODS[f"{m}|form_cal"] = (f"{lab}, d_F cal.", "ours", fm.FR, True)
        fm.METHODS[f"{m}|form"] = (f"{lab}, d_F uncalibrated", "ours", fm.FR, True)
        fm.METHODS[f"{m}|shape"] = (f"{lab}, d_P", "ours", fm.SR, True)


def precheck_open(X: dict, fm) -> dict:
    """PREREG_dgcnn_open_ava.md sec. 3: BEFORE reading the DGCNN-Open embeddings, Spearman FR (point and CI) of
    massive_open against ``massive_eval/ava256/desc/spearman.csv`` (confirmatory reading) and MdAE (point and CI) against
    ``posthoc/mm_agreement/agreement.csv``, same rows and replicates; gap > TOL = stop, nothing read or written."""
    import numpy as np
    import pandas as pd
    rows, x = X["rows"], X["cols"]["massive_open|form_cal"]
    V = fm.replicas({"m": x}, {"fr": X["gt"], "sr": X["gt"]}, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): rows},
                    ["m"], WORKERS["n"])[:, 0, 0, 0]
    s = pd.read_csv(ma.SRC["ava_me"])
    s = s[(s["passo"] == "confirmatory (+inf)") & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") &
          (s["colonna"] == "massive_open|form_cal")]
    Vm = ma.boot(ma.Pair(x[rows], X["gt"][rows]), X["sa"][rows], X["sb"][rows], X["counts"])[:, ma.STATS.index("mdae")]
    q = pd.read_csv(PAPER_MM / "agreement.csv")
    q = q[(q["dominio"] == "ava256") & (q["colonna"] == "massive_open|form_cal") & (q["righe"] == "nocrop") &
          (q["stat"] == "mdae")]
    out = {"spearman": float(np.max(np.abs(np.subtract((V[0], *fm.ci(V)), s[["rho", "ic_lo", "ic_hi"]].iloc[0])))) if len(s) == 1
           else np.inf,
           "mdae": float(np.max(np.abs(np.subtract((Vm[0], *ma.ci(Vm)), q[["valore", "lo", "hi"]].iloc[0])))) if len(q) == 1
           else np.inf}
    print(f"[dg-ma] before reading DGCNN-Open, massive_open on Ava: gap {out}", flush=True)
    if not max(out.values()) <= TOL:
        raise SystemExit(f"massive_open not reproduced on Ava ({out}): DGCNN-Open not read, nothing written")
    return out


def ava_view(fp, fm, _orig=ma.ava_view) -> dict:
    """``ma.ava_view`` + columns, S per mesh and c of the DGCNN seeds (embeddings from ava_embed.py)."""
    import numpy as np
    X = _orig(fp, fm)
    if SET["name"] == "open":
        X["ctrl"]["before_reading"] = precheck_open(X, fm)
    import conf_eval as ce                       # experiments/ava256 on the path thanks to ma.ava_view
    root = ae.OUT_OPEN if SET["name"] == "open" else ae.OUT
    for pre in DG:
        e = json.loads((root / pre / "embed.json").read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), SimpleNamespace(keys=X["keys"]))
        if SET["name"] == "open":
            c = open_c(pre)[0]
            want = json.loads(ae.calib_path(int(pre[-4:]), True).read_text())["checkpoint"]
            if Path(ck).resolve() != Path(want).resolve():
                raise SystemExit(f"{pre}: Ava embeddings with checkpoint {ck}, the calibration is of {want}")
        else:
            c = float(json.loads((EV / "backbone_ablation/compact/calib" / pre / "calib.json").read_text())["c_median"])
        for k, d in fp.distances(Z, X["ia"], X["ib"], ck, (c, c)).items():
            if k in ("form_cal", "form", "shape") and SET["name"] == "open":
                d = np.where(np.isfinite(d), d, np.inf)      # PREREG sec. 3: +inf on the rows, none removed
            if k in ("form_cal", "form", "shape", "Sa", "Sb"):
                X["cols"][f"{pre}|{k}"] = d
        X["ctrl"][f"{pre}|non_finiti"] = {"mesh": int((~np.isfinite(Z).all(1)).sum()), "righe_nocrop": int(
            (~np.isfinite(X["cols"][f"{pre}|form_cal"][X["rows"]])).sum())}
        X["mesh"]["S"][pre] = np.exp(Z[:, 0])
        X["ctrl"][f"{pre}|c"] = c
    return X


class PairInf(ma.Pair):
    """``ma.Pair`` that allows x = +inf (non-finite Open embedding on Ava, PREREG sec. 3): medians, MdRE and ratios
    remain defined (+inf at the tail), MAE / mean bias / CCC / Deming become inf or NaN. With finite x = ``ma.Pair``."""

    def __init__(self, x, y):
        import numpy as np
        x = np.asarray(x, np.float64)
        super().__init__(np.where(np.isposinf(x), 0.0, x), y)       # same checks as ma.Pair on the rest
        self.x = x
        self.e = self.x - self.y
        self.ae = np.abs(self.e)
        self.re = 100.0 * self.ae / self.y
        self.r = self.x / self.y
        self.o = {k: np.argsort(getattr(self, k), kind="stable") for k in ("e", "ae", "re", "r", "y")}


def keep_replicas(_rec=ma.records) -> None:
    """``ma.records`` that also keeps the DGCNN replicates (d_F cal. against FR, size head) for ``seed_mean``."""
    def records(V, base, keep=ma.STATS):
        pre, _, r = base["colonna"].partition("|")
        if pre in DG and r in ("", "form_cal"):
            REP[(base["dominio"], r, base.get("livello") or base["righe"], pre)] = V
        return _rec(V, base, keep)

    ma.records = records


def seed_mean(view: str) -> list:
    """Statistics of ``ma.STATS`` averaged across the DGCNN seeds replicate by replicate (95% percentile CI of the mean), with
    the minimum and maximum of the seeds (point); one row per (reading, set, stat)."""
    import numpy as np
    out = []
    if len(DG) < 2:                              # Open, primary only
        return out
    for v, r, ins in dict.fromkeys(k[:3] for k in REP if k[0] == view):
        Vs = [REP[(v, r, ins, p)] for p in DG]
        P = np.stack([x[0] for x in Vs])
        col = MEAN[SET["name"]] + (f"|{r}" if r else "")
        recs = ma.records(np.mean(Vs, axis=0), {"dominio": v, "colonna": col, "insieme": ins, "n_seeds": len(Vs)})
        out += [{**q, "min_seeds": float(P[:, k].min()), "max_seeds": float(P[:, k].max())} for k, q in enumerate(recs)]
    return out


def same_as_paper(T: dict) -> dict:
    """Rows of the paper's models (and of the competitors) of ``posthoc/mm_agreement`` against those from here (value, lo, hi;
    NaN on NaN = 0; missing rows = inf), relative tolerance ``TOL_REL`` x max(1, |value|): the recomputed columns
    (fits, weighted sums over ~4e5 rows) change in the last digits across CPU types (jobs <job> and <job> on
    <host>: 1.2e-9 on the MdRE of gnm_vb_fr, FaceScape, comparison rows; 4e-11 in deltas; 2.8e-14 on <host> and
    <host>), while a change of rows, masks or replicates moves the values by orders of magnitude more. The
    PREREG check (Spearman and MdAE of massive_open on Ava, ``precheck_open``) stays exact (TOL). ``ok`` =
    no row beyond its tolerance; ``worst`` = the farthest row."""
    import numpy as np
    import pandas as pd
    keys = {"agreement": ["dominio", "colonna", "righe", "stat"], "size": ["dominio", "colonna", "livello", "stat"],
            "deltas": ["dominio", "nostro", "colonna", "stat"]}
    out = {}
    for name, k in keys.items():
        P = pd.read_csv(PAPER_MM / f"{name}.csv")
        P = P[P["dominio"].isin(set(T[name]["dominio"]))]
        M = P.merge(T[name], on=k, how="left", suffixes=("", "_qui"), validate="one_to_one")
        vals = ["delta", "lo", "hi"] if name == "deltas" else ["valore", "lo", "hi"]
        d = np.stack([np.where(M[c].isna() & M[f"{c}_qui"].isna(), 0.0, np.abs(M[c] - M[f"{c}_qui"]).fillna(np.inf))
                      for c in vals], axis=1)
        tol = TOL_REL * np.fmax(1.0, np.abs(M[vals].to_numpy(np.float64)))
        x = np.nan_to_num(d / tol, nan=np.inf).max(axis=1) if len(P) else np.zeros(0)
        w = int(np.argmax(x)) if len(P) else None
        out[name] = {"righe": int(len(P)), "max_abs": float(d.max()) if len(P) else np.nan,
                     "max_scarto_su_tolleranza": float(x.max()) if len(P) else 0.0, "ok": bool((x <= 1).all()),
                     "worst": {**{c: str(M.iloc[w][c]) for c in k}, "scarto": float(d[w].max())} if len(P) else None}
    return out


def repro_dg(view: str, X: dict, fm, workers: int) -> dict:
    """Spearman and CI of ``form_cal`` (FR, nocrop) of DGCNN on the rows and replicates of ma against the DGCNN evaluations."""
    import pandas as pd
    cols = {f"{p}|form_cal": X["cols"][f"{p}|form_cal"] for p in DG}
    V = fm.replicas(cols, {"fr": X["gt"], "sr": X["gt"]}, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): X["rows"]},
                    list(cols), workers)
    src = CHECK.get(view, CHECK_DEV)
    s = pd.read_csv(src, dtype={"perturbazione": str})
    s = s[(s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") & ((s["dominio"] == view) | (view == "ava256"))]
    if "passo" in s:
        s = s[s["passo"] == "common"]
    out = {}
    for mi, p in enumerate(DG):
        r = s[s["colonna"] == f"{p}|form_cal"]
        if len(r) != 1:
            out[p] = f"{len(r)} rows in {src.relative_to(REPO)}"
            continue
        r, x = r.iloc[0], V[:, 0, 0, mi]
        lo, hi = fm.ci(x)
        out[p] = {"rho": float(x[0]), "ic": [float(lo), float(hi)], "fonte": [float(r["rho"]), float(r["ic_lo"]),
                                                                               float(r["ic_hi"])],
                  "max_abs": float(max(abs(x[0] - r["rho"]), abs(lo - r["ic_lo"]), abs(hi - r["ic_hi"])))}
    return out


def open_spearman(view: str, X: dict, fm, workers: int) -> list:
    """Spearman (FR: d_F cal.; SR: d_P) of the Open seeds and of FORMA-Open on the nocrop rows and the replicates of ma, i.e. the
    cells of tab:main on the development domains and on FaMoS; FORMA-Open against its source (``ma.SRC`` me / me_fv, common
    step) as a check (``fonte_max_abs``). Not Ava-256: the confirmatory reading is that of dg_ava.py --open."""
    import numpy as np
    import pandas as pd
    if view == "ava256":
        return []
    cols = {f"{p}|{r}": X["cols"][f"{p}|{r}"] for p in [*DG, "massive_open"] for r in ("form_cal", "shape")}
    V = fm.replicas(cols, {"fr": X["gt"], "sr": X["gt_sr"]}, X["sa"], X["sb"], X["counts"],
                    {("nocrop", "-"): X["rows"]}, list(cols), workers)
    src = pd.read_csv(ma.SRC["me_fv" if view in ("faceverse", "faceverse_neutral") else "me"], dtype={"perturbazione": str})
    src = src[(src["passo"] == "common") & (src["insieme_righe"] == "nocrop") & (src["dominio"] == view)]
    out = []
    for k, c in enumerate(cols):
        g = "fr" if c.endswith("|form_cal") else "sr"
        x = V[:, 0, list(fm.GTS).index(g), k]
        lo, hi = fm.ci(x)
        r = {"dominio": view, "colonna": c, "gt": g, "rho": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi),
             "n_righe": int(len(X["rows"])), "seme": X["seed"], "fonte_max_abs": np.nan}
        if c.startswith("massive_open|"):
            q = src[(src["colonna"] == c) & (src["gt"] == g)]
            r["fonte_max_abs"] = float(np.max(np.abs(np.subtract((r["rho"], lo, hi), q[["rho", "ic_lo", "ic_hi"]].iloc[0]))))\
                if len(q) == 1 else np.inf
        out.append(r)
    return out


def open_dae(view: str, X: dict) -> list:
    """DGCNN-Open - FORMA-Open on the per-pair errors (d_F cal. against FR, nocrop rows, replicates of ma): ``dae_med`` =
    weighted median of |e_A| - |e_B| (``ma_fits.Paired``, the statistic of fits/deltas.csv), ``dae_mean`` and ``dmdae`` =
    MdAE(A) - MdAE(B). Negative = DGCNN-Open closer to FR."""
    import numpy as np
    import ma_fits as mf
    rows = X["rows"]
    a, b, y, cnt = X["sa"][rows], X["sb"][rows], X["gt"][rows], X["counts"]
    xb = X["cols"]["massive_open|form_cal"][rows]
    Vb = ma.boot(ma.Pair(xb, y), a, b, cnt)[:, ma.STATS.index("mdae")]
    out = []
    for p in DG:
        xa = X["cols"][f"{p}|form_cal"][rows]
        P = mf.Paired(xa - y, xb - y)
        T = np.array([P.stats(c[a] * c[b]) for c in cnt])
        dm = ma.boot(ma.Pair(xa, y), a, b, cnt)[:, ma.STATS.index("mdae")] - Vb
        for st, x in (("dae_med", T[:, 0]), ("dae_mean", T[:, 1]), ("dmdae", dm)):
            lo, hi = ma.ci(x)
            out.append({"dominio": view, "righe": "nocrop", "n_righe": int(len(rows)), "a": f"{p}|form_cal",
                        "b": "massive_open|form_cal", "stat": st, "delta": float(x[0]), "lo": lo, "hi": hi,
                        "p_le0": float((x[1:] <= 0).mean()), "n_boot": int(np.isfinite(x[1:]).sum())})
    return out


def model_deltas(view: str, X: dict) -> list:
    """Paired deltas of the ``ma.STATS`` statistics (d_F cal. against FR, nocrop rows, replicates of ma) between DGCNN
    (per seed and mean of the seeds replicate by replicate) and the DN models: Open, Full; Compact: Compact of the same seed and mean
    of the 2 seeds (amendment of 28/10 of PREREG_dgcnn_ava.md: |delta MdAE| <= 0.15 mm against Open); Open: also
    s1234 - s2345 (PREREG_dgcnn_open_ava.md sec. 4-5)."""
    import numpy as np
    rows, a, b = X["rows"], X["sa"][X["rows"]], X["sb"][X["rows"]]
    y = X["gt"][rows]
    mean = MEAN[SET["name"]]
    V = {p: ma.boot(ma.Pair(X["cols"][f"{p}|form_cal"][rows], y), a, b, X["counts"])
         for p in [*DG, "massive_open", "massive_main", "factorized_s1234", "factorized_s2345"]}
    V[mean] = np.mean([V[p] for p in DG], axis=0)
    V["dn_media2"] = (V["factorized_s1234"] + V["factorized_s2345"]) / 2
    ours = [*DG, mean] if len(DG) > 1 else [*DG]
    pairs = [(o, c) for o in ours for c in ("massive_open", "massive_main")]
    if SET["name"] == "compact":
        pairs += [(list(DG)[0], "factorized_s1234"), (list(DG)[1], "factorized_s2345"), (mean, "dn_media2")]
    else:
        pairs += [tuple(DG)[:2]] if len(DG) > 1 else []
    out = []
    for o, c in pairs:
        for k, st in enumerate(ma.STATS):
            d = V[o][:, k] - V[c][:, k]
            lo, hi = ma.ci(d)
            if st == "mdae" and c == "massive_open":        # replicates for open_verdict.py (amendment of 29/10)
                REPD[f"{o}|{c}"] = d
            out.append({"dominio": view, "righe": "nocrop", "n_righe": int(len(rows)), "a": o, "b": c, "stat": st,
                        "a_valore": float(V[o][0, k]), "b_valore": float(V[c][0, k]), "delta": float(d[0]),
                        "lo": lo, "hi": hi, "n_boot": int(np.isfinite(d[1:]).sum())})
    return out


def main() -> None:
    import numpy as np
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(ma.VIEWS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--set", default="compact", choices=tuple(SETS), help="compact: 3 seeds; open: FORMA-DGCNN-Open")
    p.add_argument("--seeds", default=None, help="only --set open: seeds of DG_OPEN_RUNS (1234 = primary alone)")
    a = p.parse_args()
    WORKERS["n"] = a.workers
    SET["name"] = a.set
    DG.update(SETS[a.set])
    if a.set == "open":
        seeds = [int(s) for s in (a.seeds or ",".join(map(str, ae.OPEN_RUNS))).split(",")]
        for m in [m for m in DG if int(m[-4:]) not in seeds]:
            del DG[m]
        OUTS["open"] = OUTS["open"] / ae.seeds_tag(seeds)
        ma.Pair = PairInf                        # +inf of the non-finite embeddings (ava_view), PREREG sec. 3
    elif a.seeds:
        raise SystemExit("--seeds only with --set open")
    import bb_compact as bbc
    import cd_eval as cd
    _reg = cd.mem.register

    def reg() -> None:                           # as bb_compact.main (rs): the paper's massive models, then DGCNN
        _reg()
        if a.set == "open":
            register_open(cd.fm)
        else:
            bbc.register(cd.fm, {m: bbc.MODELS[m] for m in DG})

    cd.mem.register = reg
    ma.MODELS.update(DG)
    ma.ava_view = ava_view
    keep_replicas()
    ma.OUT = OUTS[a.set]
    ma.selftest()
    ns = ma.setup()
    fm, cal = ns["fm"], ns["cal"]
    print(f"[dg-ma] {a.set}: calibrated c: {cal}", flush=True)
    Sz, A, Dl, Mn, Sp, Dae = [], [], [], [], [], []
    Md = None
    import subprocess
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no", "--", "experiments/point_variants",
                            "experiments/mm_agreement", "v3_work/trainer/tools/fact_paired.py"], capture_output=True, text=True).stdout
    ctrl = {"stamp": {**ma.stamp(), "uncommitted_code": dirty.splitlines()}, "set": a.set, "c": cal,
            "prereg": "experiments/massive/PREREG_dgcnn_open_ava.md" if a.set == "open" else "experiments/point_variants/PREREG_dgcnn_ava.md"}
    if a.set == "open":                          # header of results.md (ma.write_md): the Ava MdAE is confirmatory
        ctrl["label"] = ("CONFIRMATORY for the MdAE on Ava-256 of dgcnnopen_s1234 against massive_open (PREREG_dgcnn_open_ava.md "
                             "sec. 4); everything else POST HOC, DESCRIPTIVE")
    for v in a.views.split(","):
        t0 = time.time()
        X = ma.load(v, ns)
        s, ag, d, ctrl[v], _ = ma.run_view(v, X, fm, cal, a.workers)
        ctrl[v]["reproduction"] = {**ma.repro(v, X, fm, a.workers),
                                   **(repro_dg(v, X, fm, a.workers) if a.set == "compact" else {})}
        Sz, A, Dl, Mn = Sz + s, A + ag, Dl + d, Mn + seed_mean(v)
        if a.set == "open":
            Sp, Dae = Sp + open_spearman(v, X, fm, a.workers), Dae + open_dae(v, X)
        if v == "ava256":
            Md = model_deltas(v, X)
        print(f"[dg-ma] {v}: {time.time() - t0:.0f}s, rows {ctrl[v]['n_righe_nocrop']}, comparison "
              f"{ctrl[v]['n_righe_confronto']}, reproduction {ctrl[v]['reproduction']}", flush=True)
        del X
    Sz, A, Dl = pd.DataFrame(Sz), pd.DataFrame(A), pd.DataFrame(Dl)
    # checks before writing: Spearman of the paper's models and rows of posthoc/mm_agreement identical
    sp = {f"{v}|{m}": ctrl[v]["reproduction"][m] for v in a.views.split(",") for m in PAPER_MODELS}
    ctrl["equal_to_mm_agreement"] = same_as_paper({"agreement": A, "size": Sz, "deltas": Dl})
    bad = [k for k, x in sp.items() if not (isinstance(x, dict) and x["max_abs"] <= TOL)] + \
        [k for k, x in ctrl["equal_to_mm_agreement"].items() if not x["ok"]] + \
        [f"{r['dominio']}|{r['colonna']}|{r['gt']}" for r in Sp if r["colonna"].startswith("massive_open|")
         and not r["fonte_max_abs"] <= TOL]
    print(f"[dg-ma] equal to posthoc/mm_agreement: {ctrl['equal_to_mm_agreement']}", flush=True)
    if bad:
        raise SystemExit(f"[dg-ma] the paper's models do NOT reproduce ({bad}): nothing written to {ma.OUT}")
    ma.OUT.mkdir(parents=True, exist_ok=True)
    Sz.to_csv(ma.OUT / "size.csv", index=False)
    A.to_csv(ma.OUT / "agreement.csv", index=False)
    Dl.to_csv(ma.OUT / "deltas.csv", index=False)
    if Mn:
        pd.DataFrame(Mn).to_csv(ma.OUT / "mean.csv", index=False)
    if Sp:                                       # Open: cells of tab:main (development, FaMoS) and dae_med against FORMA-Open
        pd.DataFrame(Sp).to_csv(ma.OUT / "spearman_dev.csv", index=False)
        pd.DataFrame(Dae).to_csv(ma.OUT / "dae.csv", index=False)
    if Md is not None:
        pd.DataFrame(Md).to_csv(ma.OUT / "deltas_models_ava.csv", index=False)
        if a.set == "open":
            np.savez(ma.OUT / "replicates_delta_mdae.npz", **REPD)
    (ma.OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    ma.write_md(Sz, A, Dl, ctrl)
    assert np.isfinite(A["valore"]).any()


if __name__ == "__main__":
    main()

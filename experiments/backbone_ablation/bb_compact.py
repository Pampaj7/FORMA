#!/usr/bin/env python3
"""Backbone ablation on the Compact recipe (PLAN_v2.md part A): the encoders trained with the
FORMA-Compact recipe (v3_work/trainer/ablations/c3f/train_body.sh, arms factorized<encoder>) in the SAME evaluations as the
tables of the paper, with the scripts of the paper imported and unchanged. Here only the registration of the models, like
``experiments/massive_eval/me_matrix.py`` for Full and Open.

    v3_work/unified_gt/run.sh experiments/backbone_ablation/bb_compact.py matrix --workers 64   (fm_eval: main table)
    v3_work/unified_gt/run.sh experiments/backbone_ablation/bb_compact.py xdisc --workers 8     (cd_eval: cross-discretization)
    v3_work/unified_gt/run.sh experiments/backbone_ablation/bb_compact.py rs --workers 16       (rs.py xdisc: ranking stability)
    ... matrix --alias --views hifi3d --out <test>   (test of the registration: FORMA-Compact s1234 registered a
        second time as an encoder; identical columns and delta 0 expected)
    ... <step> --outdir <dir>   outputs in <dir>/matrix, <dir>/xdisc, <dir>/rank_stability instead of OUT (variants
        without operators, experiments/point_variants: part A stays as it is); c and calibrations always from OUT/calib

Models (``MODELS``): columns ``<arm>_s<seed>|form_cal``, ``|form``, ``|shape`` from the embeddings of eval_body.sh
(steps form, fvn, famos) at epoch 072, i.e. like ``fact_paired.MODELS`` for FORMA-Compact; only the
models with the calibration are registered. c from the calibration IDENTICAL to that of the paper (calib_ckpt.sbatch: fact_calib.calib_one
on the same synthetic held-out set, 297,000 pairs) in ``<OUT>/calib/<column>/calib.json``, fixed before scoring.
Paired deltas (``matrix`` only), same seed, same reading, same replicates of ``fm_eval.records``:
  * ``encoder``: encoder - RERUN DiffusionNet (``factorizeddnrerun``: same store, same GPUs), the PRIMARY one;
  * ``encoder_vs_paper``: encoder - FORMA-Compact of the paper (descriptive);
  * ``rerun_vs_paper``: rerun DiffusionNet - FORMA-Compact of the paper (effect of hardware, TF32 and store).
The replicates of the registered columns and of the references (nocrop set, common step) also go into
``replicas_<domain>.npz`` (keys ``<gt>|<column>``), for the multi-seed deltas of ``bb_delta.py``.
Outputs in ``experiments/runs/evidence/backbone_ablation/compact/<step>``: nothing under the outputs of the paper. Cross-template and costs: ``ct_ckpt.py`` and ``cc.py points`` (launch_v2.sh).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in ("experiments/full_matrix", "experiments/massive_eval", "experiments/cross_discretization", "experiments/rank_stability"):
    sys.path.insert(0, str(REPO / _p))

OUT = REPO / "experiments/runs/evidence/backbone_ablation/compact"
RERUN = "factorizeddnrerun"
# competitors of the conservation criterion (bb_delta.COMPETITORS): their replicates go into replicas_<domain>.npz
COMPETITORS = ("flame2023_vb_comp", "flame2023_vb_fr", "plugin:realy|mm", "gnm_vb_comp", "gnm_vb_sr")
ENCODERS = {RERUN: "DiffusionNet rerun", "factorizeddgcnn": "DGCNN", "factorizedpointnet": "PointNet",
            "factorizeddgcnnpure": "DGCNN pure", "factorizedpointnetpure": "PointNet pure",
            # variants without operators (experiments/point_variants/PREREG_point.md); dgcnnpure is their P4
            "factorizedpnctrlpure": "PointNet pure, geometry store", "factorizedpnstratpure": "PointNet pure, stratified",
            "factorizedpnfourierpure": "PointNet pure, Fourier", "factorizedbpspure": "BPS pure"}
SEEDS = (1234, 2345, 3456)            # 3456: part A reduced to 3 seeds (design notes (not included))
# screening arms evaluated ONLY with native sampling: label <arm>native (cpu/cpu_embed.NATIVE)
NATIVE = ("factorizedpnctrlpure", "factorizedpnstratpure", "factorizedpnfourierpure", "factorizedbpspure",
          "factorizeddgcnnpure")
# column -> (variant of the eval_body.sh tag, seed, label)
MODELS = {f"{a}{'native' * (a in NATIVE)}_s{s}": (a + "native" * (a in NATIVE) + ("" if s == 1234 else f"s{s}"), s,
                                                  f"Compact recipe, {lab}, seed {SEEDS.index(s) + 1}")
          for a, lab in ENCODERS.items() for s in SEEDS}
ALIAS = {"aliascompact_s1234": ("factorized", 1234, "ALIAS of Compact seed 1 (registration check)")}


def models(alias: bool) -> dict:
    """The registrable models: with the calibration (or the test alias, c from factorized_calibration.csv)."""
    if alias:
        return ALIAS
    return {m: v for m, v in MODELS.items() if (OUT / "calib" / m / "calib.json").exists()}


def register(fm, M: dict) -> list:
    """Columns in ``fact_paired.MODELS``, c in ``fact_paired.calibration``, rows in ``fm_eval.METHODS``; returns the
    pairs (encoder, Compact of the same seed) for the deltas."""
    fp = fm.fp
    fp.MODELS += [(m, v, "072") for m, (v, _, _) in M.items()]
    _calibration = fp.calibration

    def calibration() -> dict:
        base = _calibration()
        cal = {}
        for m, (v, s, _) in M.items():
            if m in ALIAS:
                cal[m] = base[f"{v}_s{s}"]
            else:
                c = json.loads((OUT / "calib" / m / "calib.json").read_text())
                cal[m] = (c["c_median"], c["c_ls"])
        return {**base, **cal}

    fp.calibration = calibration
    pairs = []
    for m, (_, s, lab) in M.items():
        fm.METHODS[f"{m}|form_cal"] = (f"{lab}, d_F cal.", "ours", fm.FR, True)
        fm.METHODS[f"{m}|form"] = (f"{lab}, d_F uncalibrated", "ours", fm.FR, True)
        fm.METHODS[f"{m}|shape"] = (f"{lab}, d_P", "ours", fm.SR, True)
        refs = [(f"factorized_s{s}", "rerun_vs_paper" if m.startswith(RERUN) else "encoder_vs_paper")]
        if m in MODELS and not m.startswith(RERUN):
            refs.insert(0, (f"{RERUN}_s{s}", "encoder"))
        for ref, kind in refs:
            pairs += [("fr", f"{m}|{r}", f"{ref}|{r}", kind) for r in ("form_cal", "form")]
            pairs.append(("sr", f"{m}|shape", f"{ref}|shape", kind))
    return pairs


def patch_records(fm, pairs: list) -> None:
    """``fm_eval.records`` + the encoder - Compact deltas on the same replicates (like me_matrix.patch_records)."""
    _records = fm.records

    def records(view, V, gkeys, groups, methods, meta, seed, n_subj, tag=""):
        S, Dl = _records(view, V, gkeys, groups, methods, meta, seed, n_subj, tag)
        mi = {m: k for k, m in enumerate(methods)}
        if not tag and ("nocrop", "-") in gkeys:          # replicates for bb_delta.py: nocrop, common step
            gi = gkeys.index(("nocrop", "-"))
            cols = {c for _, a, b, _ in pairs for c in (a, b) if c in mi} | {c for c in COMPETITORS if c in mi} | \
                {c for c in mi if c.startswith("factorized_s")}         # the two seeds of the paper (conservation)
            fm.OUT_W.mkdir(parents=True, exist_ok=True)
            np.savez(fm.OUT_W / f"replicas_{view}.npz", seed=seed, n_subj=n_subj,
                     **{f"{gt}|{c}": V[:, gi, ti, mi[c]] for ti, gt in enumerate(fm.GTS) for c in sorted(cols)})
        for gi, g in enumerate(gkeys):
            for ti, gt in enumerate(fm.GTS):
                for pg, a, b, kind in pairs:
                    if pg != gt or a not in mi or b not in mi:
                        continue
                    xa, xb = V[:, gi, ti, mi[a]], V[:, gi, ti, mi[b]]
                    d = xa - xb
                    if not np.isfinite(d[0]):
                        continue
                    lo, hi = fm.ci(d)
                    bb = d[1:][np.isfinite(d[1:])]
                    Dl.append({"dominio": view, "gt": gt, "insieme_righe": g[0], "perturbazione": g[1],
                               "n_righe": len(groups[g]), "n_soggetti": n_subj, "seme": seed, "passo": tag or "common",
                               "tipo": kind, "confronto": f"{meta[a][0]} - {meta[b][0]}", "ruolo": "-",
                               "piu_allineato": "-", "metodo_a": meta[a][0], "colonna_a": a,
                               "post_hoc_a": fm.post_hoc(a, view), "metodo_b": meta[b][0], "colonna_b": b,
                               "post_hoc_b": fm.post_hoc(b, view), "rho_a": xa[0], "rho_b": xb[0], "delta": d[0],
                               "ic_lo": lo, "ic_hi": hi, "p_le0": float((bb <= 0).mean()) if len(bb) else np.nan})
        return S, Dl

    fm.records = records


def table_rows(M: dict) -> list:
    """Rows of ``cd_eval.TABLE`` (FR column, SR column) of the registered models, like those of Compact."""
    return ([(f"{lab}, d_F calibrated", f"{m}|form_cal", None) for m, (_, _, lab) in M.items()] +
            [(f"{lab}, d_P", None, f"{m}|shape") for m, (_, _, lab) in M.items()])


def main() -> None:
    step = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    alias = "--alias" in sys.argv
    if alias:
        sys.argv.remove("--alias")
    outdir = OUT
    if "--outdir" in sys.argv:
        i = sys.argv.index("--outdir")
        outdir = Path(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    M = models(alias)
    if not M:
        raise SystemExit(f"no model with the calibration in {OUT / 'calib'}")
    print(f"[bb-compact] {step}: {', '.join(M)}", flush=True)
    import fm_eval as fm
    if step == "matrix":
        patch_records(fm, register(fm, M))
        if "--out" not in sys.argv:
            sys.argv += ["--out", str(outdir / "matrix")]
        fm.main()
    elif step in ("xdisc", "rs"):
        import cd_eval as cd
        _reg = cd.mem.register

        def reg() -> None:                       # setup() of cd_eval: the massive models of the paper, then the encoders
            _reg()
            register(fm, M)

        cd.mem.register = reg
        cd.TABLE += table_rows(M)
        cd.COLS = list(dict.fromkeys(c for _, a, b in cd.TABLE for c in (a, b) if c))
        cd.OUT = outdir / "xdisc"
        if step == "xdisc":
            cd.main()
        else:
            import rs
            rs.OUT = outdir / "rank_stability"
            sys.argv.insert(1, "xdisc")
            rs.main()
    else:
        raise SystemExit("step: matrix | xdisc | rs")


if __name__ == "__main__":
    main()

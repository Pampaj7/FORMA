#!/usr/bin/env python3
"""The 6 topologies with a RANDOM PER-MESH expression on the FaceScape identities of the development set.

    experiments/run.sh experiments/zs3dmm/dev_fs_expr_topologies.py --identities-dir datasets/DEV_FACESCAPE/identities \\
        --out-dir datasets/DEV_FACESCAPE/expr_topo --gt-dir datasets/DEV_FACESCAPE/gt --n-cores 32
    (dev_fs_build.sbatch)

Twin of ``make_zs_expr_topologies.py`` (FaceVerse set with expressions), which only knows
FaceVerse and GNM; rules imported from there and from ``make_ict_topologies.py``, not rewritten:
  - for each (identity, topology) an independent expression vector, seed
    ``[--seed, identity number, topology index]``, with the FaceVerse WS5 recipe
    (3-8 active blendshapes, U(0.3, 1.0)) on the pool of the 51 FaceScape blendshapes: the file has no
    names, hence no gaze exclusion (``v3_work/mm/loaders.load_facescape``);
  - identity = the z of ``identities/identity_weights.json``, mesh = the bilinear forward of the
    library (``BilinearModel``: core . id . exp, weights residual against the neutral);
  - topology derived from the patch with expression with ``make_remesh`` / ``make_crop`` /
    ``make_noisy`` / ``make_down8k`` / ``make_up60k``, same targets;
  - only for the ``crop``: if with the expression the crop removes nothing it is redrawn, up to 20
    times (same rule, counted in the manifest).

The FaceScape core (2.4 GB) stays in the main process: for each identity it computes the
(3n, 52) matrix of the identity on the 52 raw expressions and passes it to the worker, which derives from it
the patches for any expression weight. Displacement and manifest as in ``make_zs_expr_topologies``
(maxabs convention, sd between subjects, with ``--gt-dir`` the ratio to the GT distance from the nearest
subject), plus the reference of the FaceVerse set with expressions if it is on disk.

Output: ``fsNNNN_GTready_<topology>.npz`` (V/F), ``expression_vectors.json`` (sparse vectors
``{bsNN: weight}`` per identity and topology), ``manifest.json``. Resumable per identity.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
# At module level: with the spawn start method the workers re-execute this file.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

import mesh_ops as mo  # noqa: E402
from make_ict_topologies import VARIANTS, make_down8k, make_noisy, make_remesh, make_up60k, triangle_targets  # noqa: E402
from make_zs_expr_topologies import (ICT_REFERENCE, MAX_CROP_DRAWS, maxabs_normalize,  # noqa: E402
                                     nearest_distances, sha256)
from v3_work.mm.model import COEF_HIGH, COEF_LOW, N_ACTIVE_MAX, N_ACTIVE_MIN, sample_expression_coefficients  # noqa: E402

PREFIX = "fs"
FV_EXPR_MANIFEST = REPO_ROOT / "datasets" / "FACEVERSE_ZS" / "expr_topo" / "manifest.json"

_F: np.ndarray | None = None
_EXPR = None


def _init(faces: np.ndarray, expr) -> None:
    global _F, _EXPR
    _F, _EXPR = faces, expr


def patch(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Patch (n, 3) from M (3n, 52, raw expressions) and residual weights w (51)."""
    a = np.concatenate([[1.0 - w.sum()], w])
    return (M @ a).reshape(-1, 3)


def process_subject(task: tuple[str, np.ndarray, str, int, bool]) -> tuple[str, str, dict]:
    subject, M, out_dir_str, seed, overwrite = task
    out_dir = Path(out_dir_str)
    out = {v: out_dir / f"{subject}_GTready_{v}.npz" for v in VARIANTS}
    num = int(subject[len(PREFIX):])
    try:
        M = M.astype(np.float64)
        n_expr = len(_EXPR.names)
        V0 = patch(M, np.zeros(n_expr))
        N0 = maxabs_normalize(V0)
        diameter = float(np.linalg.norm(N0.max(axis=0) - N0.min(axis=0)))
        vectors, means, maxima, crop_draws, n_written, counts = {}, [], [], 0, 0, []
        for t_idx, variant in enumerate(VARIANTS):
            rng = np.random.default_rng([seed, num, t_idx])
            built = None
            for draw in range(1, MAX_CROP_DRAWS + 1):
                w = sample_expression_coefficients(rng, _EXPR)
                V = patch(M, w)
                base = mo.prepare_open_surface(*mo.as_arrays(V, _F))
                if len(base[1]) != len(_F):
                    return "[fail]", f"{subject}/{variant}: the patch is not a clean surface", {"subject": subject}
                if variant != "crop":
                    break
                built = mo.make_crop(*base)   # the mesh_ops crop returns the patch intact if it would remove >15%
                if len(built[0]) != len(base[0]):
                    crop_draws = draw
                    break
            else:
                return "[fail]", f"{subject}/crop: crop identical to the patch for {MAX_CROP_DRAWS} expressions", \
                    {"subject": subject}
            vectors[variant] = {_EXPR.names[i]: float(w[i]) for i in np.flatnonzero(w)}
            d = np.linalg.norm(maxabs_normalize(V) - N0, axis=1)
            means.append(float(d.mean()))
            maxima.append(float(d.max()))
            if overwrite or not out[variant].exists():
                down_target, up_target = triangle_targets(len(base[1]))
                builders = {
                    "original": lambda: base,
                    "remesh": lambda: make_remesh(*base),
                    "crop": lambda: built,
                    "noisy": lambda: make_noisy(*base, seed=int(subject[-4:])),
                    "down8k": lambda: make_down8k(*base, target=down_target),
                    "up60k": lambda: make_up60k(*base, target=up_target),
                }
                mo.save_variant(*builders[variant](), path=out[variant])
                n_written += 1
            with np.load(out[variant]) as z:
                counts.append(f"{variant}={len(z['V'])}/{len(z['F'])}")
        stats = {"subject": subject, "diameter": diameter, "vectors": vectors, "mean_shift": means,
                 "max_shift": maxima, "crop_draws": crop_draws}
        return "[ok]", f"{subject} wrote={n_written} shift_mean={np.mean(means):.5f} " + " ".join(counts), stats
    except Exception as exc:  # a broken identity must not kill the batch
        return "[fail]", f"{subject}: {exc}", {"subject": subject}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="facescape")
    p.add_argument("--identities-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--n-subjects", type=int, default=0, help="0 = all")
    p.add_argument("--n-cores", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gt-dir", type=Path, default=None,
                   help="neutral GT: adds to the manifest the displacement relative to the nearest subject")
    a = p.parse_args()

    from v3_work.mm import load_model
    m = load_model(a.model)
    m._guard("eval")
    weights = json.loads((a.identities_dir / "identity_weights.json").read_text())
    subjects = sorted(s for s in weights if s.startswith(PREFIX))
    if a.n_subjects:
        subjects = subjects[: a.n_subjects]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(subjects)} identities x {len(VARIANTS)} topologies, one expression per mesh -> {a.out_dir}", flush=True)
    print(f"pool {len(m.expr.pool)}/{m.n_expr} blendshapes, {N_ACTIVE_MIN}-{N_ACTIVE_MAX} active, coefficients "
          f"U({COEF_LOW}, {COEF_HIGH}), seed [{a.seed}, identity, topology]", flush=True)

    # (3n, 52) per identity, float32 (7.9 MB): only this is passed to the workers
    tasks = ((s, m._identity_core(np.asarray(weights[s])).astype(np.float32), str(a.out_dir), int(a.seed),
              a.overwrite) for s in subjects)
    if a.n_cores > 1:
        pool_p = mp.get_context("spawn").Pool(processes=a.n_cores, initializer=_init, initargs=(m.faces, m.expr))
        results = pool_p.imap_unordered(process_subject, tasks, chunksize=1)
    else:
        _init(m.faces, m.expr)
        pool_p, results = None, map(process_subject, tasks)
    tally, failures, collected = {"[ok]": 0, "[fail]": 0}, [], []
    try:
        for i, (status, msg, stats) in enumerate(results, start=1):
            tally[status] += 1
            if status == "[fail]":
                failures.append(msg)
            else:
                collected.append(stats)
            if status != "[ok]" or i % 100 == 0 or i <= 3:
                print(f"[{i}/{len(subjects)}] {status} {msg}", flush=True)
    finally:
        if pool_p is not None:
            pool_p.close()
            pool_p.join()
    print(f"\nDone. ok={tally['[ok]']} fail={tally['[fail]']}")
    for msg in failures[:20]:
        print(f"  - {msg}")
    if tally["[fail]"]:
        raise SystemExit(1)

    # Check: at zero expression the neutral patch of dev_fs_identities.py must be recovered.
    with np.load(a.identities_dir / f"{subjects[0]}.npz") as z:
        V_id = z["V"].astype(np.float64)
    V_zero = patch(m._identity_core(np.asarray(weights[subjects[0]])), np.zeros(m.n_expr))
    neutral_check = float(np.abs(V_zero - V_id).max())
    if not neutral_check < 1e-4 * float(np.abs(V_id).max()):
        raise SystemExit(f"{subjects[0]}: patch at zero expression differs from the neutral identity ({neutral_check})")
    collected.sort(key=lambda s: s["subject"])
    (a.out_dir / "expression_vectors.json").write_text(json.dumps({
        "blendshapes": m.expr.names, "pool": [m.expr.names[i] for i in m.expr.pool], "excluded": [],
        "note": "sparse vectors per (identity, topology): RESIDUAL weights against the neutral (FaceScape toolkit); "
                "the blendshapes not listed have weight 0",
        "vectors": {s["subject"]: s["vectors"] for s in collected},
    }, indent=1) + "\n")

    mean_shift = np.asarray([s["mean_shift"] for s in collected], dtype=np.float64)
    max_shift = np.asarray([s["max_shift"] for s in collected], dtype=np.float64)
    per_subject = mean_shift.mean(axis=1)
    n_active = [len(v) for s in collected for v in s["vectors"].values()]
    # "open mouth" reference: the blendshape that moves the mean patch the most (bs20, 4.4 mm)
    V0m = patch(m._identity_core(np.zeros(m.n_id)), np.zeros(m.n_expr))
    jaw = int(np.argmax([np.linalg.norm(m.expr_basis_at(np.zeros(m.n_id))[:, :, k], axis=1).mean()
                         for k in range(m.n_expr)]))
    w_ref = np.zeros(m.n_expr)
    w_ref[jaw] = 1.0
    d_ref = np.linalg.norm(maxabs_normalize(patch(m._identity_core(np.zeros(m.n_id)), w_ref)) - maxabs_normalize(V0m), axis=1)
    shift = {
        "mean": float(mean_shift.mean()), "sd": float(mean_shift.std()),
        "min": float(mean_shift.min()), "max": float(mean_shift.max()),
        "max_shift_mean": float(max_shift.mean()), "max_shift_max": float(max_shift.max()),
        "between_subject_sd": float(per_subject.std()),
        "between_subject_min": float(per_subject.min()),
        "between_subject_max": float(per_subject.max()),
        "diameter_mean": float(np.mean([s["diameter"] for s in collected])),
        "crop_draws": {"n_redrawn": int(sum(s["crop_draws"] > 1 for s in collected)),
                       "max": int(max(s["crop_draws"] for s in collected))},
        f"{m.expr.names[jaw]}_1.00_mean_identity": {"mean": float(d_ref.mean()), "max": float(d_ref.max())},
        "ict_reference": ICT_REFERENCE,
    }
    if FV_EXPR_MANIFEST.is_file():
        fv = json.loads(FV_EXPR_MANIFEST.read_text())["shift_maxabs"]
        shift["faceverse_reference"] = {k: fv[k] for k in ("mean", "between_subject_sd", "diameter_mean") if k in fv}
    if a.gt_dir is not None:
        nn = nearest_distances(a.gt_dir, PREFIX)
        ratio = mean_shift / np.asarray([nn[s["subject"]] for s in collected])[:, None]
        shift["shift_over_nn"] = {"median": float(np.median(ratio)), "p25": float(np.percentile(ratio, 25)),
                                  "p75": float(np.percentile(ratio, 75)), "mean": float(ratio.mean()),
                                  "nn_median": float(np.median(list(nn.values())))}
    model_file = Path(m.info["file"])
    manifest = {
        "domain": "facescape", "prefix": PREFIX, "role": m.role,
        "model_file": str(model_file), "model_sha256": sha256(model_file),
        "identities_manifest_sha256": sha256(a.identities_dir / "manifest.json"),
        "n_subjects": len(collected), "topologies": list(VARIANTS),
        "expression": {"pool_size": int(len(m.expr.pool)), "excluded": [], "n_active": [N_ACTIVE_MIN, N_ACTIVE_MAX],
                       "coef_uniform": [COEF_LOW, COEF_HIGH], "seed": a.seed,
                       "seed_rule": "default_rng([seed, identity number, topology index in VARIANTS])",
                       "n_active_mean": float(np.mean(n_active)),
                       "weights": "residuals against the neutral (FaceScape toolkit), 51 blendshapes without names"},
        "shift_maxabs": shift,
        "neutral_check_max_abs": neutral_check,
        "gt": "neutral: the GT of the neutral set (build_zs_gt.py on the NEUTRAL originals), not recomputed",
    }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("displacement maxabs: " + json.dumps(shift), flush=True)


if __name__ == "__main__":
    main()

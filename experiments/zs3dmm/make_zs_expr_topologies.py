#!/usr/bin/env python3
"""The 6 topologies with a RANDOM EXPRESSION PER MESH, on the identities of a zero-shot domain (FaceVerse, GNM).

    experiments/run.sh experiments/zs3dmm/make_zs_expr_topologies.py --domain fv --model-file <faceverse_simple_v2.npy> \\
        --identities-dir datasets/FACEVERSE_ZS/identities --out-dir datasets/FACEVERSE_ZS/expr_topo --n-cores 32
    experiments/run.sh experiments/zs3dmm/make_zs_expr_topologies.py --domain gnm --prefix gnm --model-file <gnm_head.npz> \\
        --identities-dir datasets/GNM_ZS/identities --out-dir datasets/GNM_ZS/expr_topo --gt-dir datasets/GNM_ZS/gt ...
    (zs_build_expr.sbatch, FORMA_ZS_EXPR=1)

Test of the identity GT: the GT remains that of the NEUTRAL shapes (``build_zs_gt.py`` on the neutral
``original`` meshes, reused as is), while every mesh entering the comparisons carries
its own expression. For each (identity, topology) an independent expression vector is drawn,
the head ``V = shape(w) + exBase @ c`` is generated (GNM: ``expression_basis``, in neutral
pose) with the SAME identity weights
``w`` of ``identities/identity_weights.json``, the face patch is taken and ONLY
that topology is derived from it, with the rules of ``v2_work/genict/make_ict_topologies.py`` (imported, not
rewritten: ``make_remesh``, ``make_crop``, ``make_noisy``, ``make_down8k``, ``make_up60k``, same
triangle targets). Two compared meshes hence always have different expressions, even between
topologies of the same subject.

FaceVerse sampling (the recipe of ``experiments/ict/ict_expressions_random.py``, WS5 on ICT, transferred):
  - pool: the 52 ARKit blendshapes of FaceVerse (``exp_name_list``) minus the 8 ``eyeLook*``
    (gaze direction, semantic exclusion as on ICT): 44 remain;
  - 3..8 active blendshapes, without replacement; coefficient U(0.3, 1.0) on each. The ARKit
    coefficients have [0, 1] as semantic range (0 = neutral, 1 = full expression): the range
    is inside that of the model, and below 0.3 the blendshape is barely visible;
  - seed ``[--seed, identity number, topology index]``: it depends only on
    (identity, topology), not on the order of the workers;
  - only for the ``crop``: if with the drawn expression the ``mesh_ops`` crop removes nothing
    (it happens with a wide-open mouth: the band would exceed 15% of the vertices) the expression is
    redrawn from the same generator, up to 20 times. It shifts the distribution of the expressions
    of the crop only, which is downgraded and reported separately; the manifest counts the redraws.

GNM sampling (PCA expression basis by regions, not ARKit blendshapes: no active subset
nor [0, 1] range):
  - pool: the 350 components ``lower_face_region`` (150), ``left_eye_region`` and
    ``right_eye_region`` (100 + 100); ``tongue`` (32) and ``pupils`` (1) at zero, outside the
    face region;
  - all active, i.i.d. coefficients N(0, ``GNM_EXPR_SIGMA``^2): the prior of the basis (README:
    typical range -3..3) at a fixed amplitude. ``GNM_EXPR_SIGMA`` is calibrated ONCE, before
    any eval, so that the relative amplitude is that of the FaceVerse benchmark: per-mesh median
    of (mean displacement / GT distance from the nearest subject) = ``FV_REFERENCE`` (see the
    constant); same seed, same crop redraw rule.

Displacement: with the benchmark convention (each of the two meshes maxabs-normalized on
its own), patch with expression against neutral patch of the same identity, on the original
topology (dense correspondence). The manifest reports mean, maximum, standard deviation ACROSS
SUBJECTS (if it were ~0 the disturbance would be common-mode, the defect of the first WS5) and the
jawOpen at 1.0 reference (GNM: ``lower_face_region_000`` at 3), next to the ICT numbers (0.017
mean with this recipe, 0.042 jawOpen at 1.0, diameter 2.18). With ``--gt-dir`` also the ratio
between the displacement of each mesh and the GT distance (maxabs, not normalized) of its subject from the
nearest subject of the pool, the measure with which amplitudes are compared across domains.

Output: ``<prefix>NNNN_GTready_<topology>.npz`` (V/F, as ``make_zs_topologies.py``),
``expression_vectors.json`` (sparse vectors per identity and topology; GNM: dense vectors of the pool
in ``expression_vectors.npz``), ``manifest.json``.
Resumable: skips the identities with all 6 topologies, unless ``--overwrite``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
# At module level: with the spawn start method the workers re-execute this file.
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

import mesh_ops as mo  # noqa: E402
from make_ict_topologies import (  # noqa: E402
    VARIANTS,
    make_down8k,
    make_noisy,
    make_remesh,
    make_up60k,
    triangle_targets,
)

GAZE_PREFIX = "eyeLook"   # eyeLook{Down,In,Out,Up}{Left,Right}: 8 blendshapes, excluded from the pool
N_ACTIVE_MIN = 3          # bounds included
N_ACTIVE_MAX = 8
COEF_LOW = 0.3
COEF_HIGH = 1.0
MAX_CROP_DRAWS = 20       # redraws of the crop expression when the crop removes nothing
ICT_REFERENCE = {"recipe_mean_shift": 0.017, "jawOpen_1.00_mean": 0.042, "diameter": 2.18}

GNM_POOL_GROUPS = ("lower_face_region", "left_eye_region", "right_eye_region")
GNM_EXPR_SIGMA = None      # calibrated on FV_REFERENCE, see below
# FaceVerse reference (expr_topo of build 1056xxx, recomputed by experiments/scratch/gnm/calib.py):
# per-mesh median of displacement / GT distance from the nearest subject.
FV_REFERENCE = {"shift_over_nn_median": None}
# Reference expression per domain (the "jawOpen at 1.0" of the manifest): name, coefficient.
REFERENCE_EXPRESSION = {"fv": ("jawOpen", 1.0), "gnm": ("lower_face_region_000", 3.0)}

_MODEL: dict | None = None
_EXPR: dict | None = None
_POOL: tuple[int, ...] = ()
_DOMAIN = ""


def maxabs_normalize(V: np.ndarray) -> np.ndarray:
    """Center on the mean, division by max|coordinate| (``GTReadyDatasetNPZ``, ``ict_expressions_random``)."""
    Vc = np.asarray(V, dtype=np.float64)
    Vc = Vc - Vc.mean(axis=0, keepdims=True)
    scale = float(np.abs(Vc).max())
    return Vc / scale if scale > 1e-6 else Vc * 0.0


def sample_expression(rng: np.random.Generator, n_pool: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (in the pool) of the active blendshapes and their coefficients, for a single expression."""
    n_active = int(rng.integers(N_ACTIVE_MIN, N_ACTIVE_MAX + 1))
    indices = rng.choice(n_pool, size=n_active, replace=False)
    coefficients = rng.uniform(COEF_LOW, COEF_HIGH, size=n_active)
    return indices, coefficients


def sample_expression_gnm(rng: np.random.Generator, n_pool: int) -> tuple[np.ndarray, np.ndarray]:
    """GNM: the whole pool active, coefficients N(0, GNM_EXPR_SIGMA^2)."""
    return np.arange(n_pool), rng.normal(0.0, GNM_EXPR_SIGMA, size=n_pool)


def _load(domain: str, model_file: str) -> tuple[dict, dict]:
    if domain == "fv":
        import fv_model
        return fv_model.load_fv(model_file), fv_model.load_fv_expressions(model_file)
    if domain == "gnm":
        import gnm_model
        return gnm_model.load_gnm(model_file), gnm_model.load_gnm_expressions(model_file)
    raise SystemExit(f"--domain {domain}: expression basis available only for fv (FaceVerse v2) and gnm (GNM Head)")


def expression_pool(domain: str, expr: dict) -> tuple[tuple[int, ...], list[str]]:
    """Indices of the pool in the expression basis and excluded names."""
    names = expr["names"]
    if domain == "gnm":
        pool = tuple(i for g in GNM_POOL_GROUPS for i in expr["groups"][g])
        if len(pool) != 350:
            raise SystemExit(f"expected 350 components {GNM_POOL_GROUPS}, found {len(pool)}")
        return pool, [n for i, n in enumerate(names) if i not in set(pool)]
    excluded = [n for n in names if n.startswith(GAZE_PREFIX)]
    if len(excluded) != 8:
        raise SystemExit(f"expected 8 blendshape {GAZE_PREFIX}*, trovati {excluded}")
    return tuple(i for i, n in enumerate(names) if not n.startswith(GAZE_PREFIX)), excluded


def _init(domain: str, model_file: str, pool: tuple[int, ...]) -> None:
    global _MODEL, _EXPR, _POOL, _DOMAIN
    _MODEL, _EXPR = _load(domain, model_file)
    _POOL = pool
    _DOMAIN = domain


def expressed_patch(w: np.ndarray, coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Face patch (V, F) for identity ``w`` and dense expression ``coef`` (52,)."""
    from hifi_model import face_patch, hifi_shape_mesh
    V_head = hifi_shape_mesh(w, _MODEL) + _EXPR["exprdirs"] @ coef
    return face_patch(V_head, _MODEL)


def process_subject(task: tuple[str, list[float], str, int, bool]) -> tuple[str, str, dict]:
    subject, weights, out_dir_str, seed, overwrite = task
    out_dir = Path(out_dir_str)
    out = {v: out_dir / f"{subject}_GTready_{v}.npz" for v in VARIANTS}
    num = int("".join(ch for ch in subject if ch.isdigit()))
    try:
        w = np.asarray(weights, dtype=np.float64)
        n_expr = _EXPR["exprdirs"].shape[2]
        V0, F = expressed_patch(w, np.zeros(n_expr))
        N0 = maxabs_normalize(V0)
        diameter = float(np.linalg.norm(N0.max(axis=0) - N0.min(axis=0)))
        vectors, means, maxima, counts, crop_draws = {}, [], [], [], 0
        n_written = 0
        for t_idx, variant in enumerate(VARIANTS):
            rng = np.random.default_rng([seed, num, t_idx])
            built = None
            sample = sample_expression_gnm if _DOMAIN == "gnm" else sample_expression
            for draw in range(1, MAX_CROP_DRAWS + 1):
                indices, coefficients = sample(rng, len(_POOL))
                coef = np.zeros(n_expr)
                coef[[_POOL[int(i)] for i in indices]] = coefficients
                V, Fp = expressed_patch(w, coef)
                base = mo.prepare_open_surface(*mo.as_arrays(V, Fp))
                if len(base[1]) != len(Fp):
                    return "[fail]", f"{subject}/{variant}: the patch is not a clean surface", {"subject": subject}
                if variant != "crop":
                    break
                # The mesh_ops crop returns the patch INTACT if it would remove more than 15% of the
                # vertices (zs_check_crop.py), and with some expressions (wide-open mouth) it
                # does so. Here this cannot be seen by comparing with the original, which has another
                # expression: the count is checked and the expression of the crop only is redrawn,
                # from the same generator (deterministic). The crop is reported separately.
                built = mo.make_crop(*base)
                if len(built[0]) != len(base[0]):
                    crop_draws = draw
                    break
            else:
                return "[fail]", f"{subject}/crop: crop identical to the whole patch for {MAX_CROP_DRAWS} expressions", \
                    {"subject": subject}
            if _DOMAIN == "gnm":  # dense, in the order of the pool
                vectors[variant] = [float(c) for c in coefficients]
            else:
                vectors[variant] = {_EXPR["names"][_POOL[int(i)]]: float(c) for i, c in zip(indices, coefficients)}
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
        stats = {"subject": subject, "diameter": diameter, "vectors": vectors,
                 "mean_shift": means, "max_shift": maxima, "crop_draws": crop_draws}
        return "[ok]", f"{subject} wrote={n_written} shift_mean={np.mean(means):.5f} " + " ".join(counts), stats
    except Exception as exc:  # a broken identity must not kill the batch
        return "[fail]", f"{subject}: {exc}", {"subject": subject}


def jaw_reference(weights: list[float]) -> dict:
    """jawOpen at 1.0 (GNM: ``REFERENCE_EXPRESSION``) on the first identity, same measure as the
    displacement (``--demo`` of ICT)."""
    w = np.asarray(weights, dtype=np.float64)
    n_expr = _EXPR["exprdirs"].shape[2]
    V0, _ = expressed_patch(w, np.zeros(n_expr))
    coef = np.zeros(n_expr)
    name, value = REFERENCE_EXPRESSION[_DOMAIN]
    coef[_EXPR["names"].index(name)] = value
    V1, _ = expressed_patch(w, coef)
    d = np.linalg.norm(maxabs_normalize(V1) - maxabs_normalize(V0), axis=1)
    return {"mean": float(d.mean()), "max": float(d.max())}


def nearest_distances(gt_dir: Path, prefix: str) -> dict[str, float]:
    """Per subject, the GT distance (vertex-mean-L2 maxabs, NOT divided by the maximum) from the nearest one."""
    with np.load(gt_dir / f"{prefix}_matrix_distances_maxabs.npz") as z:
        D = z["D_orig"].astype(np.float64)
        names = [str(n) for n in z["names"]]
    D = D * json.loads((gt_dir / "manifest.json").read_text())["normalization_scale"]["maxabs"]
    np.fill_diagonal(D, np.inf)
    return dict(zip(names, D.min(axis=1)))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--domain", required=True)
    p.add_argument("--model-file", type=Path, required=True)
    p.add_argument("--identities-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prefix", default="fv")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--n-subjects", type=int, default=0, help="0 = all")
    p.add_argument("--n-cores", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gt-dir", type=Path, default=None,
                   help="neutral GT of the domain: adds to the manifest the displacement relative to the nearest subject")
    a = p.parse_args()

    if a.domain == "gnm" and GNM_EXPR_SIGMA is None:
        raise SystemExit("GNM_EXPR_SIGMA not yet calibrated")
    _, expr = _load(a.domain, str(a.model_file))  # fails before writing anything
    names = expr["names"]
    pool, excluded = expression_pool(a.domain, expr)

    weights = json.loads((a.identities_dir / "identity_weights.json").read_text())
    subjects = sorted(s for s in weights if s.startswith(a.prefix))
    if a.n_subjects:
        subjects = subjects[: a.n_subjects]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(s, weights[s], str(a.out_dir), int(a.seed), a.overwrite) for s in subjects]
    print(f"{len(tasks)} identities x {len(VARIANTS)} topologies, one expression per mesh -> {a.out_dir}", flush=True)
    if a.domain == "gnm":
        print(f"pool {len(pool)}/{len(names)} components {GNM_POOL_GROUPS}, all active, coefficients "
              f"N(0, {GNM_EXPR_SIGMA}^2), seed [{a.seed}, identity, topology]", flush=True)
    else:
        print(f"pool {len(pool)}/{len(names)} blendshapes (excluded {len(excluded)} {GAZE_PREFIX}*), "
              f"{N_ACTIVE_MIN}-{N_ACTIVE_MAX} active, coefficients U({COEF_LOW}, {COEF_HIGH}), "
              f"seed [{a.seed}, identity, topology]", flush=True)

    if a.n_cores > 1:
        pool_p = mp.get_context("spawn").Pool(processes=a.n_cores, initializer=_init,
                                              initargs=(a.domain, str(a.model_file), pool))
        results = pool_p.imap_unordered(process_subject, tasks)
    else:
        _init(a.domain, str(a.model_file), pool)
        pool_p, results = None, map(process_subject, tasks)

    tally = {"[ok]": 0, "[fail]": 0}
    failures, collected = [], []
    try:
        for i, (status, msg, stats) in enumerate(results, start=1):
            tally[status] += 1
            if status == "[fail]":
                failures.append(msg)
            else:
                collected.append(stats)
            if status != "[ok]" or i % 100 == 0 or i <= 3:
                print(f"[{i}/{len(tasks)}] {status} {msg}", flush=True)
    finally:
        if pool_p is not None:
            pool_p.close()
            pool_p.join()
    print(f"\nDone. ok={tally['[ok]']} fail={tally['[fail]']}")
    for msg in failures[:20]:
        print(f"  - {msg}")
    if tally["[fail]"]:
        raise SystemExit(1)

    _init(a.domain, str(a.model_file), pool)
    # Check: at zero expression the neutral patch of zs_identities.py must be obtained again.
    with np.load(a.identities_dir / f"{subjects[0]}.npz") as z:
        V_id = z["V"].astype(np.float64)
    V_zero, _ = expressed_patch(np.asarray(weights[subjects[0]]), np.zeros(_EXPR["exprdirs"].shape[2]))
    neutral_check = float(np.abs(V_zero - V_id).max())
    if not neutral_check < 1e-4 * float(np.abs(V_id).max()):
        raise SystemExit(f"{subjects[0]}: zero-expression patch differs from the neutral identity ({neutral_check})")
    collected.sort(key=lambda s: s["subject"])
    if a.domain == "gnm":
        # 500 x 6 x 350 coefficients: in json they would be tens of MB.
        np.savez_compressed(a.out_dir / "expression_vectors.npz",
                            subjects=np.array([s["subject"] for s in collected]), topologies=np.array(VARIANTS),
                            pool=np.array([names[i] for i in pool]),
                            coef=np.asarray([[s["vectors"][v] for v in VARIANTS] for s in collected]))
        vectors_note = ("dense vectors of the pool in expression_vectors.npz: coef[subject, topology, component], "
                        "the components outside the pool have coefficient 0")
        vectors_json = None
    else:
        vectors_note = "sparse vectors per (identity, topology): the blendshapes not listed have coefficient 0"
        vectors_json = {s["subject"]: s["vectors"] for s in collected}
    (a.out_dir / "expression_vectors.json").write_text(json.dumps({
        "blendshapes": names,
        "pool": [names[i] for i in pool],
        "excluded": excluded,
        "note": vectors_note,
        "vectors": vectors_json,
    }, indent=1) + "\n")

    mean_shift = np.asarray([s["mean_shift"] for s in collected], dtype=np.float64)
    max_shift = np.asarray([s["max_shift"] for s in collected], dtype=np.float64)
    per_subject = mean_shift.mean(axis=1)
    n_active = [len(v) for s in collected for v in s["vectors"].values()]
    ref_name, ref_value = REFERENCE_EXPRESSION[a.domain]
    shift = {
        "mean": float(mean_shift.mean()), "sd": float(mean_shift.std()),
        "min": float(mean_shift.min()), "max": float(mean_shift.max()),
        "max_shift_mean": float(max_shift.mean()), "max_shift_max": float(max_shift.max()),
        # 0 = all subjects move the same: the disturbance would not touch the ranking
        "between_subject_sd": float(per_subject.std()),
        "between_subject_min": float(per_subject.min()),
        "between_subject_max": float(per_subject.max()),
        "diameter_mean": float(np.mean([s["diameter"] for s in collected])),
        "crop_draws": {"n_redrawn": int(sum(s["crop_draws"] > 1 for s in collected)),
                       "max": int(max(s["crop_draws"] for s in collected))},
        f"{ref_name}_{ref_value:.2f}": jaw_reference(weights[subjects[0]]),
        "ict_reference": ICT_REFERENCE,
    }
    seed_rule = "default_rng([seed, identity number, topology index in VARIANTS])"
    if a.domain == "gnm":
        recipe = {"pool_size": len(pool), "pool_groups": list(GNM_POOL_GROUPS), "excluded": excluded,
                  "coef_normal_sigma": GNM_EXPR_SIGMA, "all_active": True, "seed": a.seed, "seed_rule": seed_rule,
                  "sigma_calibration": f"median displacement / distance from the nearest one = FaceVerse {FV_REFERENCE}"}
    else:
        recipe = {"pool_size": len(pool), "excluded": excluded, "n_active": [N_ACTIVE_MIN, N_ACTIVE_MAX],
                  "coef_uniform": [COEF_LOW, COEF_HIGH], "seed": a.seed, "seed_rule": seed_rule,
                  "n_active_mean": float(np.mean(n_active))}
    if a.gt_dir is not None:
        nn = nearest_distances(a.gt_dir, a.prefix)
        ratio = mean_shift / np.asarray([nn[s["subject"]] for s in collected])[:, None]
        shift["shift_over_nn"] = {"median": float(np.median(ratio)), "p25": float(np.percentile(ratio, 25)),
                                  "p75": float(np.percentile(ratio, 75)), "mean": float(ratio.mean()),
                                  "nn_median": float(np.median(list(nn.values()))),
                                  "fv_reference": FV_REFERENCE}
    manifest = {
        "domain": a.domain, "prefix": a.prefix,
        "model_file": str(a.model_file), "model_sha256": sha256(a.model_file),
        "identities_manifest_sha256": sha256(a.identities_dir / "manifest.json"),
        "n_subjects": len(collected), "topologies": list(VARIANTS),
        "expression": recipe,
        "shift_maxabs": shift,
        "neutral_check_max_abs": neutral_check,
        "gt": "neutral: the zero-shot GT (build_zs_gt.py on the NEUTRAL originals), not recomputed",
    }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("displacement maxabs: " + json.dumps(shift), flush=True)


if __name__ == "__main__":
    main()

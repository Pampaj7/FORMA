#!/usr/bin/env python3
"""Synthetic identities (shape only, neutral) of a never-seen 3DMM, for the zero-shot test.

    experiments/run.sh experiments/zs3dmm/zs_identities.py --domain hifi --model-file <AI-NEXT-Shape.mat> \
        --n-identities 500 --out-dir datasets/HIFI3D/identities
    experiments/run.sh experiments/zs3dmm/zs_identities.py --domain fv --model-file <faceverse_simple_v2.npy> ...
    experiments/run.sh experiments/zs3dmm/zs_identities.py --domain gnm --model-file <gnm_head.npz> ...

Twin of ``v2_work/genict/generate_identities.py``: writes ``<prefix>0000.npz`` ... (keys
``V`` float32 of the face patch, ``F`` int32, ``weights``), an ``identity_weights.json``
with all the vectors and a ``manifest.json`` with parameters, fingerprint of the model file,
model description (layout, scale, region: ``hifi_model`` / ``fv_model`` / ``gnm_model``) and
the distinctness check. Prefix ``hifi``, ``fv`` or ``gnm``.

Coefficients
------------
As in ICT: all the modes of the model, N(0, 1) without truncation (``--trunc 0``). For HIFI3D it is
also the official sampler (``test_basis_io.py``: ``np.random.normal(size=[1, n_basis])``).
GNM: only the 170 ``head_*`` bases (eyes and teeth at zero), zero expression, neutral pose.
The bases of the three models are already scaled by the standard deviation of the modes (verified on the
norms in ``hifi_model`` / ``fv_model`` / ``gnm_model``): ``weights`` are the STANDARDIZED
coefficients z, and it is on these that ``build_zs_gt.py`` computes the GT in the coefficients.

Frame and units
---------------
The frame of the model stays as it is, just as ICT keeps its own. The UNITS do not enter the numbers
(maxabs for GT and Chamfer, unit area for the operators). The ORIENTATION DOES: the model
(xyz_dn) receives the xyz coordinates as input features, and in training it has only seen the frame
of its data (BFM: y down, nose towards -z; ICT: y up, nose towards +z) with rotations of
a few degrees. HIFI3D is in the ICT frame, FaceVerse in the BFM one (measured, experiments/scratch/hifi3d/
frames.py); GNM in the ICT frame (+Y up, +Z nose, in metres: experiments/scratch/gnm/frame_check.py).
Intrinsic operators, per-vertex GT and Chamfer instead do not depend on the frame.
The frame test is FORMA_ZS_FRAME in zs_zeroshot.sbatch.

Pool
----
500 identities = the ICT held-out pool (``eval_view_heldout``). No model has seen these
3DMMs: the zero-shot draws 100 subjects from the pool with the same ``rebuild_subject_split`` and the
same arguments as the ICT zero-shot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

import fv_model  # noqa: E402
import gnm_model  # noqa: E402
import hifi_model  # noqa: E402
from hifi_model import face_patch, sha256  # noqa: E402
from generate_identities import min_triangle_area, sample_weights  # noqa: E402  (genict)
from pairdist import offdiag_stats, vertex_mean_l2_matrix  # noqa: E402

DOMAINS = {
    "hifi": ("hifi", hifi_model.load_hifi, hifi_model.shape_mesh),
    "fv": ("fv", fv_model.load_fv, fv_model.shape_mesh),
    "gnm": ("gnm", gnm_model.load_gnm, gnm_model.shape_mesh),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--domain", required=True, choices=sorted(DOMAINS))
    p.add_argument("--model-file", type=Path, required=True)
    p.add_argument("--n-identities", type=int, default=500)
    p.add_argument("--n-shape", type=int, default=0, help="0 = all the modes of the .mat")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--trunc", type=float, default=0.0,
                   help="0 = N(0,1) without truncation, as in ICT and as the HIFI3D sampler")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="auto", help="torch device for the shape-space check")
    p.add_argument("--skip-shape-check", action="store_true")
    a = p.parse_args()

    prefix, load, shape_mesh = DOMAINS[a.domain]
    model = load(a.model_file, n_shape=a.n_shape)  # fails before writing anything
    info = model["info"]
    k = int(model["shapedirs"].shape[2])
    print(f"[zs-id] {a.domain} {a.model_file}: v={info['n_verts_head']} f={info['n_faces_head']}, "
          f"modes {k}/{info['n_basis_in_file']}, layout {info['layout']}, scale: {info['scaling']}; "
          f"face region: {info['face_vertices']} vertices, {info['face_faces_largest_component']} "
          f"triangles", flush=True)

    rng = np.random.default_rng(a.seed)
    weights = sample_weights(rng, a.n_identities, k, a.sigma, a.trunc)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    verts = np.empty((a.n_identities, len(model["face_vertices"]), 3), dtype=np.float32)
    worst_area = np.inf
    F_out = None
    for i, w in enumerate(weights):
        V, F = face_patch(shape_mesh(w, model), model)
        F_out = F
        verts[i] = V
        worst_area = min(worst_area, min_triangle_area(V, F))
        np.savez_compressed(a.out_dir / f"{prefix}{i:04d}.npz", V=V.astype(np.float32),
                            F=F.astype(np.int32), weights=w)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{a.n_identities}", flush=True)

    (a.out_dir / "identity_weights.json").write_text(json.dumps(
        {f"{prefix}{i:04d}": [float(x) for x in w] for i, w in enumerate(weights)}) + "\n")
    np.save(a.out_dir / "face_vertex_indices.npy", model["face_vertices"])

    wd = pdist(weights)
    manifest = {
        "seed": a.seed,
        "sigma": a.sigma,
        "trunc": a.trunc,
        "n_shape": k,
        "n_identities": a.n_identities,
        "domain": a.domain,
        "prefix": prefix,
        "model_file": str(a.model_file),
        "model_sha256": sha256(a.model_file),
        "model": info,
        "n_verts": int(verts.shape[1]),
        "n_faces": int(len(F_out)),
        "frame": a.domain,
        "min_triangle_area": worst_area,
        "weight_l2": {"min": float(wd.min()), "p1": float(np.percentile(wd, 1)),
                      "median": float(np.median(wd)), "max": float(wd.max())},
    }
    print("weight-space L2: " + json.dumps(manifest["weight_l2"]), flush=True)
    if not worst_area > 0:
        raise SystemExit(f"degenerate triangle in at least one identity (minimum area {worst_area})")

    if not a.skip_shape_check:
        print("shape-space vertex-mean-L2 over all pairs...", flush=True)
        D = vertex_mean_l2_matrix(verts, device=a.device)
        manifest["vertex_mean_l2"] = offdiag_stats(D)
        print("shape-space vertex-mean-L2: " + json.dumps(manifest["vertex_mean_l2"]), flush=True)

    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {a.n_identities} identities to {a.out_dir}")


if __name__ == "__main__":
    main()

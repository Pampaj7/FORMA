#!/usr/bin/env python3
"""Bilinear FaceScape identities (shape only, neutral) of the DEVELOPMENT set, in the format of ``zs_identities.py``.

    experiments/run.sh experiments/zs3dmm/dev_fs_identities.py --n-identities 500 --seed 1234 \\
        --out-dir datasets/DEV_FACESCAPE/identities
    (dev_fs_build.sbatch)

Twin of ``zs_identities.py`` for a model that file does not know, on the loader of the
``v3_work/mm`` library (``load_model("facescape")``: file v1.6 300_52_id, region
``fv_indices_front``, 12,596 vertices / 24,765 triangles, mm, +y up and +z nose as in ICT and HIFI3D).
Same outputs: ``fsNNNN.npz`` (``V`` float32 of the patch, ``F`` int32, ``weights``),
``identity_weights.json``, ``face_vertex_indices.npy``, ``manifest.json`` with fingerprint of the file,
model description and the distinctness check.

Coefficients: z ~ N(0, 1) WITHOUT truncation on all 300 modes, as the zero-shot sets
(``sample_identity(tails=False, trunc=0)``: same ``rng.normal`` stream), where z is the
standardized identity factor (w = id_mean + sqrt(id_var) z: the sampler of the
FaceScape toolkit). ``weights`` are the z: on these ``build_zs_gt.py`` computes the GT in the coefficients.

FaceScape is ``role="dev"`` (design notes (not included)): here it is sampled with ``purpose="eval"``; a
training generator that asked for it would get ``RoleError``.

Pool of 500, like the other zero-shot sets: ``zs_stage.py`` draws 100 from it (rebuild_subject_split,
seed 1234), and those are the ones evaluated.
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

from v3_work.mm import load_model  # noqa: E402
from hifi_model import sha256  # noqa: E402
from generate_identities import min_triangle_area  # noqa: E402  (genict)
from pairdist import offdiag_stats, vertex_mean_l2_matrix  # noqa: E402

PREFIX = "fs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="facescape", help="facescape (300 modes) or facescape50")
    p.add_argument("--n-identities", type=int, default=500)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-shape-check", action="store_true")
    a = p.parse_args()

    m = load_model(a.model)  # fails before writing anything
    print(f"[dev-fs-id] {m.name} ({m.role}): {m.n_verts} vertices, {len(m.faces)} triangles, {m.n_id} modes, "
          f"region {m.region}", flush=True)
    rng = np.random.default_rng(a.seed)
    weights = np.stack([m.sample_identity(rng, tails=False, trunc=0.0, purpose="eval")
                        for _ in range(a.n_identities)])

    a.out_dir.mkdir(parents=True, exist_ok=True)
    verts = np.empty((a.n_identities, m.n_verts, 3), dtype=np.float32)
    worst_area = np.inf
    for i, w in enumerate(weights):
        V = m.mesh(w)
        verts[i] = V
        worst_area = min(worst_area, min_triangle_area(V, m.faces))
        np.savez_compressed(a.out_dir / f"{PREFIX}{i:04d}.npz", V=V.astype(np.float32),
                            F=m.faces.astype(np.int32), weights=w)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{a.n_identities}", flush=True)

    (a.out_dir / "identity_weights.json").write_text(json.dumps(
        {f"{PREFIX}{i:04d}": [float(x) for x in w] for i, w in enumerate(weights)}) + "\n")
    np.save(a.out_dir / "face_vertex_indices.npy", m.region_vertices.astype(np.int32))

    model_file = Path(m.info["file"])
    wd = pdist(weights)
    manifest = {
        "seed": a.seed,
        "sigma": 1.0,
        "trunc": 0.0,
        "n_shape": m.n_id,
        "n_identities": a.n_identities,
        "domain": "facescape",
        "prefix": PREFIX,
        "role": m.role,
        "sampler": "v3_work.mm sample_identity(tails=False, trunc=0, purpose='eval')",
        "model_file": str(model_file),
        "model_sha256": sha256(model_file),
        "model": m.describe(),
        "n_verts": m.n_verts,
        "n_faces": int(len(m.faces)),
        "frame": "facescape: +x subject's left, +y up, +z nose, mm (ICT convention)",
        "min_triangle_area": worst_area,
        "weight_l2": {"min": float(wd.min()), "p1": float(np.percentile(wd, 1)),
                      "median": float(np.median(wd)), "max": float(wd.max())},
    }
    print("weight-space L2: " + json.dumps(manifest["weight_l2"]), flush=True)
    if not worst_area > 0:
        raise SystemExit(f"degenerate triangle in at least one identity (minimum area {worst_area})")
    if not a.skip_shape_check:
        D = vertex_mean_l2_matrix(verts, device=a.device)
        manifest["vertex_mean_l2"] = offdiag_stats(D)
        print("shape-space vertex-mean-L2 (mm): " + json.dumps(manifest["vertex_mean_l2"]), flush=True)
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"wrote {a.n_identities} identities to {a.out_dir}")


if __name__ == "__main__":
    main()

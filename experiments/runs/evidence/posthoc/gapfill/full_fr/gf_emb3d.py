#!/usr/bin/env python3
"""OpenShape (PointBERT) and Uni3D-g on the meshes without crop of all the domains of supp:tab:full_fr (POST HOC / descriptive).

    singularity exec --nv $CONTAINER bash -c 'source $COMP_VENV/bin/activate; \\
        python3 experiments/runs/evidence/posthoc/gapfill/full_fr/gf_emb3d.py --model uni3d'      (gf_emb3d.sbatch, GPU)

Protocol of ``experiments/competitors/comp_embed.py`` (imported, unchanged: ``build_uni3d``, ``build_openshape``,
``install_fps_stubs``, ``mesh_points`` = 10,000 points uniform by area with the seed of the mesh, centre = mean, scale =
maximum radius, RGB 0.4; embeddings before the L2 normalization). Frame: the canonical one of the domain (+y up,
face towards +z; ``blmm.to_mm``, only its linear part is needed because ``normalize_pc`` removes centre and scale),
the same as GW and ULRSSM. HIFI3D also in the native frame (``--rotation none`` of comp_embed, the printed cell), as a
check against ``experiments/runs/competitors_hifi3d/emb_<model>.npz``. Domains: HIFI3D, FaceScape (dev), FaceVerse,
FV neutral (100 subjects x 5 variants without crop), FaMoS TEST (15 gallery scans, ``bp.meshes``), Ava-256
(200 subjects x 5 variants, spec of ``massive_eval/ava256``).

Outputs (not included: FaMoS and Ava-256 data of real people): ``experiments/runs/gapfill_emb3d/<model>_<domain>[_native].npz``
(``E``, ``subjects``, ``topologies``, ``rot``).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO / "experiments" / "competitors"))
sys.path.insert(0, str(REPO / "experiments" / "baselines_mm"))
sys.path.insert(0, str(REPO / "experiments" / "baselines_param"))

import comp_embed as ce  # noqa: E402  (read only)
import blmm  # noqa: E402
import bp  # noqa: E402

OUT = REPO / "experiments" / "runs" / "gapfill_emb3d"
AVA_SPEC = REPO / "experiments/runs/evidence/massive_eval/ava256/spec.json"
NOCROP = [t for t in blmm.TOPOLOGIES if t != "crop"]
DOMAINS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")


def items(dom: str) -> list[tuple[str, str, Path]]:
    if dom == "famos":
        return bp.meshes("famos")
    return [(s, t, blmm.mesh_path(dom, s, t)) for s in blmm.subjects(dom) for t in NOCROP]


def linear(dom: str, path: Path) -> np.ndarray:
    """rot such that pts @ rot.T = linear part of ``blmm.to_mm`` (u R; FaMoS: 1 / scale of the scan)."""
    o = blmm.to_mm(dom, np.zeros((1, 3)), path.stem)
    return (blmm.to_mm(dom, np.eye(3), path.stem) - o).T


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=("uni3d", "openshape"), required=True)
    p.add_argument("--domains", default=",".join(DOMAINS))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only the first N meshes per domain (trial)")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blmm.register_spec(AVA_SPEC)
    ce.install_fps_stubs()
    with torch.device(device):
        if a.model == "uni3d":
            model, encode = ce.build_uni3d(Path(os.environ["COMP_UNI3D_SRC"]), Path(os.environ["COMP_UNI3D_CKPT"]))
        else:
            model, encode = ce.build_openshape(Path(os.environ["COMP_OPENSHAPE_SRC"]),
                                               Path(os.environ["COMP_OPENSHAPE_CKPT"]))
    model = model.to(device).eval()
    print(f"[gf-emb3d] {a.model} on {device}, {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M parameters",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [(d, False) for d in a.domains.split(",")] + ([("hifi3d", True)] if "hifi3d" in a.domains else [])
    for dom, native in runs:
        out = OUT / f"{a.model}_{dom}{'_native' if native else ''}{f'_limit{a.limit}' if a.limit else ''}.npz"
        it = items(dom)[: a.limit or None]
        rots = [np.eye(3) if native else linear(dom, Path(path)) for _, _, path in it]
        t0, E = time.time(), []
        with torch.no_grad():
            for i in range(0, len(it), a.batch):
                ch = range(i, min(i + a.batch, len(it)))
                pts = np.stack([ce.mesh_points(Path(it[k][2]), it[k][0], it[k][1], rots[k]) for k in ch])
                xyz = torch.from_numpy(pts).to(device)
                E.append(encode(xyz, torch.full_like(xyz, ce.RGB)).float().cpu().numpy())
        E = np.concatenate(E)
        if not np.isfinite(E).all():
            raise SystemExit(f"{dom}: non-finite embeddings")
        np.savez(out, E=E, subjects=np.asarray([s for s, _, _ in it]), topologies=np.asarray([t for _, t, _ in it]),
                 rot=np.stack(rots), model=a.model, native=native, n_points=ce.N_POINTS)
        print(f"[gf-emb3d] {a.model} {dom}{' (native)' if native else ''}: {E.shape} in {time.time() - t0:.0f}s -> {out}",
              flush=True)


if __name__ == "__main__":
    main()

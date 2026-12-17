#!/usr/bin/env python3
"""Per-function profile of the per-mesh fit (POST HOC): where the time of ``fit_e2e._one`` goes (same views, contexts and
synthetic meshes of ``fit_e2e.py --set synth``), to estimate the cost and the gain of a GPU port. One process, one
thread, meshes in series under ``cProfile`` (the absolute times are inflated by the profiler: the shares matter).

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/cost_e2e/fit_profile.py --work W [--n 16] [--out DIR]

Output ``<out>/fit_profile.json``: per configuration, cumulative seconds of the functions in ``FUNCS`` summed over the
meshes, the calls (e.g. NICP iterations = calls of ``_spsolve_system``) and the total of ``_one``.
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import fit_e2e as fe  # noqa: E402  (sys.path of baselines_param, mm_agreement, dgcnn)

CONFIGS = (("gnm", "vb"), ("flame2023", "vb"), ("gnm", "std"), ("flame2023", "std"))
# (file, function) -> label; CUMULATIVE seconds (the entries nest: registration > nicp > splu ...)
FUNCS = {("ir_simicp.py", "similarity_icp"): "icp_similarity (open3d)",
         ("nonrigid_icp.py", "nonrigid_icp_align"): "nicp",
         ("nonrigid_icp.py", "_spsolve_system"): "nicp: sparse system (splu + spsolve)",
         ("nonrigid_icp.py", "_find_nearest_neighbors"): "nicp: neighbours (scipy KDTree)",
         ("nonrigid_icp.py", "_triangles_to_edge_vertex_adjacent_matrix"): "nicp: adjacency (Python)",
         ("linsolve.py", "splu"): "nicp: splu (SuperLU factorization)",
         ("linsolve.py", "spsolve"): "nicp: spsolve (triangular solves with a sparse right-hand side)",
         ("bp.py", "fit_points"): "std coefficients (fit_points)",
         ("bp.py", "jaw_system"): "std: jaw_system",
         ("bp.py", "solve_coef"): "std: solve_coef",
         ("bp.py", "fit_registered"): "vB coefficients (fit_registered)",
         ("bp.py", "fit_loop"): "vB (fit_loop)",
         ("bp.py", "loop_correspondences"): "vB: correspondences",
         ("bp.py", "closest"): "vB: closest point (open3d RaycastingScene)",
         ("bp.py", "__init__"): "vB: RaycastingScene construction",
         ("bp.py", "fit_corr"): "fit_corr (vB and vB coefficients)",
         ("_optimize.py", "_minimize_scalar_bounded"): "scalar search of the jaw (scipy)",
         ("fit_e2e.py", "_one"): "total per mesh (_one)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--n", type=int, default=16, help="meshes per configuration (half GNM and half ICT)")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    import bp  # noqa: F401  (puts experiments/baselines_mm on sys.path, as fit_e2e.main)
    import blmm
    import ma_fits as mf                                            # puts v3_work/canonical_gt on sys.path
    import cgt
    import open3d as o3d
    rep = {"host": __import__("socket").gethostname(), "inizio": time.strftime("%F %T"), "open3d": o3d.__version__,
           "open3d_cuda": bool(o3d.core.cuda.is_available()), "configurazioni": {}}
    for m, var in CONFIGS:
        prm = blmm.params()
        sa = argparse.Namespace(work=a.work)
        tasks, views = fe.setup_synth(sa, m, prm)
        cn = cgt.Canon()
        fmod = mf.full_model(m)
        M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
        fe._G.update(prm=prm, cn=cn, M0=M0, Bm=Bm, dom=fmod["dom"], variant=var,
                     view={d: v[0] for d, v in views.items()}, ctx={d: v[1] for d, v in views.items()},
                     free={d: v[2] for d, v in views.items()})
        sel = [t for t in tasks if t[3] == "gnm"][:a.n // 2] + [t for t in tasks if t[3] == "ict"][:a.n // 2]
        fe._one(sel[0])                                                 # warm-up (imports), outside the profile
        pr = cProfile.Profile()
        t0 = time.perf_counter()
        pr.enable()
        res = [fe._one(t) for t in sel]
        pr.disable()
        wall = time.perf_counter() - t0
        st = pstats.Stats(pr).stats
        cum, calls = {lab: 0.0 for lab in FUNCS.values()}, {lab: 0 for lab in FUNCS.values()}
        for (fn, _, name), (_, nc, _, ct, _) in st.items():
            lab = FUNCS.get((Path(fn).name, name))
            if lab:
                cum[lab] += ct
                calls[lab] += nc
        rep["configurazioni"][f"{m}_{var}"] = {
            "mesh": len(sel), "fallite": sum(bool(r[3]) for r in res), "a_muro_profilato_s": wall,
            "fasi_s_sotto_il_profilatore": {p: float(np.sum([r[0][p] for r in res])) for p in fe.PHASES},
            "cumulativo_s": cum, "chiamate": calls,
            "vertici_template_nicp": {d: int(len(v[1]["sub"])) for d, v in views.items()}}
        print(f"[fit-profile] {m} {var}: {json.dumps(rep['configurazioni'][f'{m}_{var}'])}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fit_profile.json").write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())

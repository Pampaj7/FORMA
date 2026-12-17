#!/usr/bin/env python3
"""Cost per comparison, measured: our encoder (embedding per mesh, then d_F and d_P between vectors) against the per-pair
protocols of the matrix (ICP + Chamfer in mm, per-pair NICP in mm, metrical NoW with the detector, per-pair ULRSSM).
The implementations are those of the matrix, imported: here only the stopwatch between their steps and the reproduction
checks against the values already computed.

    v3_work/unified_gt/run.sh experiments/cost_comparison/cc.py sample  --work W            (pairs and meshes of the sample)
    experiments/outlineB/run_o3d.sh   experiments/cost_comparison/cc.py geo --metric icp|nicp --work W
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc.py det-render --work W
    experiments/recon/run_recon.sh mica experiments/cost_comparison/cc_detect.py --work W
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc.py now --work W
    experiments/run.sh                experiments/cost_comparison/cc.py ops --work W
    EXPERIMENTS_NV=--nv experiments/run.sh    experiments/cost_comparison/cc.py ours --work W               (GPU)
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc.py cmp --work W
    EXPERIMENTS_NV=--nv experiments/run.sh    experiments/cost_comparison/cc.py ulrssm --work W             (GPU)
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc.py report
    EXPERIMENTS_NV=--nv experiments/run.sh    experiments/cost_comparison/cc.py points --ckpt <epoch040_ema.pth of a _pure arm> --work W
    (cc.sbatch: all steps in one job, one L40S node; cc_gpu.sbatch: ours with the operators on GPU, ``ours
    --ops-src gpu`` = E10 ``bk``, ``--ops-src bk32`` = ``gpu_eig.eig_bk32`` of the data path; cc_points.sbatch: the point
    arms without operators of the backbone ablation, ``points``, next to ``ops`` and ``ours`` on the same node)

**Sample** (``sample``): HIFI3D view of the matrix (``pr_common.view``), topologies original, down8k, up60k. Pairs:
``N_PAIRS`` per type (original-down8k, original-up60k, down8k-up60k), drawn with ``SEED`` from the subsample of
``pr_noise.subsample`` (different subjects, different topologies), so that for every pair the already computed values
of all methods exist (NoW with the detector is computed only there). Meshes: those of the pairs; the per-mesh times are
measured on ``N_MESH`` meshes per topology drawn among these (the others are prepared once, not timed).

**Repetitions**: one warm-up round (``rep`` 0, excluded: imports, file cache, compilation) and ``--reps`` timed
rounds; per element (mesh or pair) the median of the rounds, then median and IQR across the elements (``report``).
All computation on CPU with ONE thread (``OMP_NUM_THREADS`` = 1 in cc.sbatch; onnxruntime with ``intra_op_num_threads`` 1,
torch with ``set_num_threads(1)``): the CPU times are core-seconds. GPU: ``torch.cuda.synchronize`` before every stop.

**Steps per method** (phases = ``phase`` keys of the rows; ``dev`` cpu or gpu):
  * ours (``ops``, ``ours``, ``cmp``): per mesh reading of the mesh, areanorm operators k_eig 128 (the lines of
    ``v2_work/potential/areanorm_operators.py``, DiffusionNet's ``compute_operators``), writing and reading of the npz
    of the operators (the pipeline goes through the disk), area in mm^2 of the scale table (``build_scale_table.total_area``
    x u^2), transfer and forward on GPU with the hooks of ``eval_v3.install`` and the arguments of ``d3_embed.sbatch``
    (like ``zs_embed.py`` / ``conf_embed.py``), factorized s1234 checkpoint; per pair ``fact_paired.distances`` (d_F and
    d_P from the [s, u] vectors) on ALL the pairs of N meshes, N = ``N_CMP``, in blocks of ``CMP_CHUNK`` pairs (every call
    rereads the checkpoint: fixed cost per block, measured separately with a one-pair call);
  * ICP + Chamfer in mm and per-pair NICP in mm (``geo``): ``blmm.pair_metrics`` (mode ``mm``) split into its steps:
    per mesh ``work_coords``; per pair sampling of the 4096 points with the seeds of the matrix, rigid ICP
    (``blmm.icp``), NICP (``nonrigid_icp_align``), correspondence and distance (mean p2p, mean p2tri). One direction, like
    the matrix (X = the subject with the lower index);
  * metrical NoW with the detector (``det-render``, ``cc_detect.py``, ``now``): per mesh frontal render
    (``pr_noise.render_mesh``), png, 68 insightface 1k3d68 landmarks (``pr_noise_detect.py``), back-projection (the
    lines of the ``det`` condition of ``pr_noise._prep_task``), NoW crop (``pm.crop``, radius 1.4) and surface
    of A (``pm.Surf``, built once per mesh A as in ``pr_run._task``); per pair BOTH directions (the distance is
    their mean): Procrustes, NoW rigid ICP (``pm.now_icp``) and scan-to-mesh distance (``pm.scan_to_mesh``), i.e.
    ``pm.now_pair`` with ``metrical`` true split into its steps, all points (``--now-opt`` 0, like the matrix);
  * per-pair ULRSSM (``ulrssm``, declared ``faces_xyz`` checkpoint): per mesh ``ulr_eval._prep`` (operators K 200
    on CPU, new cache at every round) and ``ulr_eval.on_gpu`` (DiffusionNet features); per pair ``ulr_common.pair_rms``
    (maps in both directions and rigid alignments, GPU).

**Checks** (``checks`` of every ``parts/<step>.json``): recomputed values against those of the matrix (``blmm``
mm, ``competitors_new/now_metrical/lmk_det``, ``competitors_new/ulrssm/faces_xyz``), landmarks and renders against those
of ``pr_noise``, embeddings against those of the L40S acceptance test (``conf_embed``) and of development, split NoW against
``pm.now_pair``.

**Outputs** in ``experiments/runs/evidence/cost_comparison/`` (``--out``): ``parts/<step>.json`` (raw rows, checks,
environment), and from ``report``: ``tempi.csv`` (raw rows of all steps), ``sintesi.csv`` (median and IQR per method,
level, phase, group), ``scale.csv`` (extrapolation to N meshes), ``results.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
PROT = EXPERIMENTS / "competitors" / "protocols"
ULR = EXPERIMENTS / "competitors" / "ulrssm"
TRAINER = REPO / "v3_work" / "trainer"
for _p in (PROT, EXPERIMENTS / "baselines_mm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VIEW = "hifi3d"
TOPOS = ("original", "down8k", "up60k")
TYPES = (("original", "down8k"), ("original", "up60k"), ("down8k", "up60k"))
N_PAIRS, N_MESH, SEED = 50, 20, 20261013
N_CMP, CMP_CHUNK = (100, 1000, 10000), 500_000
CORES_REF = 16                                      # cores of the measurement job (cc.sbatch): estimate of the wall-clock time
CKPT = REPO / ("experiments/runs/evidence/trainer_v3/ablations/c3f_runs/factorized/v3_mixed_xtopo_xyz_dn_rank0.50_id0.25_z256_"
               "w128_b4_bs5_poolmeanmax_noise60_sampler-balanced_pooling-area_meanmax_inputnorm-global_areaweights-smooth_"
               "emadecay-0.999_head-factorized_seed1234__1f5d4a90/checkpoints/epoch072_ema.pth")
SCALE_TABLE = REPO / "experiments/runs/evidence/trainer_v3/factorized/scale_tables/hifi3d_eval.npz"
EMB_L40S = REPO / "experiments/runs/ava256_shakedown/hifi3d_full/embed/eval_view/factorized_s1234/embeddings.npz"
EMB_DEV = REPO / ("experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi/data_328f2bfc1a/scale_v3factorizedfulle072_"
                  "embed/zs_zeroshot/embeddings.npz")
ULR_CKPT = EXPERIMENTS / "runs/competitors_ulrssm/faces_xyz/final.pth"
E10 = EXPERIMENTS / "evidence" / "e10_gpu_ops"
# Operators on GPU (``ours --ops-src gpu``): tolerance fixed BEFORE the measurement on the [s, u] embeddings obtained from the
# GPU operators against those from the CPU operators, same node, same job, same forward: max |dZ| <= TOL_Z_GPU. Basis:
# the floor of the CPU path itself on the L40S (CPU operators recomputed against the embeddings of the acceptance test: 5.6e-4,
# job <job>; the TF32 of the forward amplifies the differences in the last bit of the operators) and E10 (``bk`` operators at
# 1.4e-6 from the CPU on the embeddings, forward on CPU); 1e-3 stays below 1/90 of the minimum distance between identities of E10.
TOL_Z_GPU = 1e-3
CALIB = REPO / "experiments/runs/evidence/trainer_v3/factorized_calibration.csv"     # c and dp_per_unit of factorized_s1234
# ``ours --ops-src``: (method, step, operator folder, eigenvector method of gpu_ops.compute_batch)
OPS_SRC = {"cpu": ("nostro", "ours", "ops", None), "gpu": ("nostro_gpu", "ours_gpu", "ops_gpu", "bk"),
           "bk32": ("nostro_bk32", "ours_bk32", "ops_bk32", "bk32")}
OUT = EXPERIMENTS / "runs" / "evidence" / "cost_comparison"
METHODS = {"nostro": "ours (factorized s1234: embedding per mesh, d_F and d_P between vectors)",
           "icp": "ICP + Chamfer in mm (per pair)", "nicp": "per-pair NICP in mm",
           "now_det": "metrical NoW with the detector (insightface 1k3d68 on renders)",
           "ulrssm": "per-pair ULRSSM (faces_xyz)"}


# ------------------------------------------------------------------------------------------ shared

def env_info() -> dict:
    cpu = ""
    try:
        cpu = next(x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    except (OSError, StopIteration):
        pass
    out = {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"), "cpu": cpu,
           "cores_job": len(os.sched_getaffinity(0)), "python": platform.python_version(),
           "threads": {k: os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "torch" in sys.modules:
        import torch
        out.update(torch=torch.__version__, torch_threads=torch.get_num_threads())
        if torch.cuda.is_available():
            out.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    return out


def rec(rows: list, method: str, level: str, group: str, item: str, rep: int, dev: str, **phases) -> None:
    """One row per phase: (method, level mesh|coppia|blocco, group = topology or type, element, round, device)."""
    for ph, s in phases.items():
        rows.append({"method": method, "level": level, "group": group, "item": item, "rep": rep, "dev": dev,
                     "phase": ph, "s": float(s)})


def write_part(out: Path, step: str, rows: list, checks: dict, extra: dict | None = None) -> None:
    p = out / "parts" / f"{step}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"step": step, "env": env_info(), "checks": checks, **(extra or {}), "rows": rows},
                              separators=(",", ":")) + "\n")
    os.replace(tmp, p)
    print(f"[cc] {step}: {len(rows)} rows -> {p}; checks {json.dumps(checks)[:600]}", flush=True)


def load_sample(out: Path) -> dict:
    s = json.loads((out / "parts" / "sample.json").read_text())
    s["path"] = {int(k): REPO / p for k, p in s["path"].items()}
    s["topo"] = {int(k): t for k, t in s["topo"].items()}
    s["subj"] = {int(k): x for k, x in s["subj"].items()}
    return s


def mesh_rounds(S: dict, reps: int):
    """(round, mesh): round 0 on all the meshes of the sample, rounds 1..reps on the timed meshes."""
    for r in range(reps + 1):
        for k in (S["meshes"] if r == 0 else S["timed"]):
            yield r, k


def item_of(S: dict, k: int) -> str:
    return f"{S['subj'][k]}/{S['topo'][k]}"


def pair_item(S: dict, a: int, b: int) -> str:
    return f"{item_of(S, a)}|{item_of(S, b)}"


def maxdiff(x, y) -> dict:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[ok] - y[ok])
    rel = d / np.maximum(np.abs(y[ok]), 1e-12)
    return {"n": int(ok.sum()), "nan": int((~ok).sum()), "max_abs": float(d.max()) if len(d) else None,
            "max_rel": float(rel.max()) if len(d) else None, "equal": int((d == 0).sum())}


# ------------------------------------------------------------------------------------------ sample

def sample(a) -> None:
    import pr_common as pc
    import pr_noise as prn
    v = pc.view(VIEW)
    items = v["items"]
    i, j = prn.subsample(VIEW, items)
    topo = np.asarray([t for _, t, _ in items])
    rng = np.random.default_rng(SEED)
    pairs = []
    for ta, tb in TYPES:
        k = np.flatnonzero(((topo[i] == ta) & (topo[j] == tb)) | ((topo[i] == tb) & (topo[j] == ta)))
        sel = np.sort(rng.choice(k, a.n_pairs, replace=False))
        pairs += [[int(i[q]), int(j[q]), f"{ta}-{tb}"] for q in sel]
    meshes = sorted({x for p in pairs for x in p[:2]})
    timed = []
    for t in TOPOS:
        cand = [k for k in meshes if topo[k] == t]
        timed += sorted(int(x) for x in rng.choice(cand, min(a.n_mesh, len(cand)), replace=False))
    obj = {"view": VIEW, "seed": SEED, "n_pairs_per_type": a.n_pairs, "n_mesh_per_topology": a.n_mesh,
           "source": "pr_noise.subsample (subsample of the det condition)", "pairs": pairs, "meshes": meshes,
           "timed": timed, "subj": {k: items[k][0] for k in meshes}, "topo": {k: items[k][1] for k in meshes},
           "path": {k: str(Path(items[k][2]).relative_to(REPO)) for k in meshes}, "env": env_info()}
    p = a.out / "parts" / "sample.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=0) + "\n")
    print(f"[cc] sample: {len(pairs)} pairs, {len(meshes)} meshes, {len(timed)} timed per mesh -> {p}", flush=True)


# ------------------------------------------------------------------------------- ICP and NICP (blmm)

def geo(a) -> None:
    import blmm
    import facebench as fb
    import run_facebench_remesh as rfr
    sys.path.insert(0, str(blmm.EXPERIMENTS_DIR / "baselines"))
    import common as bc
    S = load_sample(a.out)
    metric = {"icp": "rigid_icp_chamfer", "nicp": "nicp_p2tri"}[a.metric]
    prm = blmm.params()
    unit = blmm.unit(VIEW, "mm", prm)
    subjects = blmm.subjects(VIEW)
    s2i = {s: n for n, s in enumerate(subjects)}
    iu, ju = np.triu_indices(len(subjects), 1)
    q_of = {(int(x), int(y)): q for q, (x, y) in enumerate(zip(iu, ju))}
    rows, C = [], {}
    for r, k in mesh_rounds(S, a.reps):
        t0 = time.perf_counter()
        C[k] = blmm.work_coords(VIEW, "mm", S["path"][k], prm)
        rec(rows, a.metric, "mesh", S["topo"][k], item_of(S, k), r, "cpu", caricamento=time.perf_counter() - t0)
    got, ref, failed = [], [], set()
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            x, y = (pa, pb) if s2i[S["subj"][pa]] < s2i[S["subj"][pb]] else (pb, pa)
            seed = q_of[(s2i[S["subj"][x]], s2i[S["subj"][y]])]
            X, Y = C[x], C[y]
            t0 = time.perf_counter()
            Xs = rfr.sample_pts(X[0], blmm.N_POINTS, seed)
            Ys = rfr.sample_pts(Y[0], blmm.N_POINTS, seed + 1)
            t1 = time.perf_counter()
            X_rig = blmm.icp(Xs, Ys, "mm")
            t2 = time.perf_counter()
            if a.metric == "icp":
                corr = fb.chamfer_correspondence(X_rig, Ys)
                d = float(np.mean(fb.p2p_distance(X_rig, Ys, corr)))
                t3 = time.perf_counter()
                rec(rows, "icp", "coppia", typ, pair_item(S, x, y), r, "cpu", campionamento=t1 - t0,
                    allineamento_rigido=t2 - t1, distanza=t3 - t2)
            else:
                try:                                                   # like pair_metrics: failed = NaN
                    X_n = fb.nonrigid_icp_align(X_rig, Ys)
                    t3 = time.perf_counter()
                    corr = fb.chamfer_correspondence(X_n, Ys)
                    d = float(np.mean(fb.p2tri_distance(X_n, Ys, corr)))
                except Exception as exc:  # noqa: BLE001  (the time spent stays in the row)
                    t3, d = time.perf_counter(), np.nan
                    failed.add(f"{pair_item(S, x, y)}: {type(exc).__name__}: {exc}")
                t4 = time.perf_counter()
                rec(rows, "nicp", "coppia", typ, pair_item(S, x, y), r, "cpu", campionamento=t1 - t0,
                    allineamento_rigido=t2 - t1, allineamento_nonrigido=t3 - t2, distanza=t4 - t3)
            if r == 0:
                D, subj, _, _, _ = bc.load_matrix(blmm.view_root(VIEW) / "mm" / "matrices" / metric /
                                                  f"{S['topo'][x]}__to__{S['topo'][y]}.npz")
                if subj != subjects:
                    raise SystemExit("subjects of the matrix different from blmm.subjects")
                got.append(d * unit)
                ref.append(D[s2i[S["subj"][x]], s2i[S["subj"][y]]])
    g, f = np.asarray(got), np.asarray(ref)
    checks = {f"{metric}_mm_vs_matrice_blmm": maxdiff(got, ref), "unit_mm": unit,
              "nan_here_and_in_matrix": int((np.isnan(g) & np.isnan(f)).sum()),
              "nan_only_here": int((np.isnan(g) & ~np.isnan(f)).sum()),
              "nan_only_in_matrix": int((~np.isnan(g) & np.isnan(f)).sum()), "fallite": sorted(failed)}
    write_part(a.out, a.metric, rows, checks)


# --------------------------------------------------------------------------------- NoW with the detector

def det_render(a) -> None:
    import pr_common as pc
    import pr_noise as prn
    import blmm
    from PIL import Image
    S = load_sample(a.out)
    v = pc.view(VIEW)
    out = a.work / "det"
    out.mkdir(parents=True, exist_ok=True)
    loc = {k: n for n, k in enumerate(S["meshes"])}
    cams, rows, same = {}, [], []
    for r, k in mesh_rounds(S, a.reps):
        t0 = time.perf_counter()
        V, F, _ = pc.mm_mesh(v, S["path"][k])
        t1 = time.perf_counter()
        img, cam, box = prn.render_mesh(V, F)
        t2 = time.perf_counter()
        Image.fromarray(img).save(out / f"{loc[k]:04d}.png")
        t3 = time.perf_counter()
        rec(rows, "now_det", "mesh", S["topo"][k], item_of(S, k), r, "cpu", caricamento=t1 - t0, render=t2 - t1,
            scrittura_png=t3 - t2)
        if r == 0:
            cams[k] = (cam["o"], cam["f"], box)
            old = np.asarray(Image.open(prn.NWORK / "det" / VIEW / f"{k:04d}.png"))
            same.append(bool(np.array_equal(old, img)))
    ks = S["meshes"]
    blmm.atomic_savez(out / "cams.npz", o=np.stack([cams[k][0] for k in ks]), f=np.asarray([cams[k][1] for k in ks]),
                      box=np.stack([cams[k][2] for k in ks]), paths=np.asarray([blmm.rel(S["path"][k]) for k in ks]),
                      img=prn.IMG)
    write_part(a.out, "det_render", rows, {"render_equal_a_pr_noise": int(sum(same)), "render": len(same)})


def now(a) -> None:
    import pr_common as pc
    import pr_metrics as pm
    import pr_noise as prn
    import pr_run as prr
    S = load_sample(a.out)
    v = pc.view(VIEW)
    loc = {k: n for n, k in enumerate(S["meshes"])}
    dd = a.work / "det"
    with np.load(dd / "cams.npz") as z, np.load(dd / "lmk2d_cc.npz") as y:
        O, Fc, P = z["o"], z["f"], y["P"]
    IMG = prn.IMG
    rows, M = [], {}
    for r, k in mesh_rounds(S, a.reps):
        V, F, _ = pc.mm_mesh(v, S["path"][k])                         # already timed in det-render
        t0 = time.perf_counter()
        # back-projection: the lines of the det condition of pr_noise._prep_task
        cam = {"o": O[loc[k]], "f": float(Fc[loc[k]])}
        scene = prn.scene_of(V, F)
        rr = prn.cast(scene, cam, P[loc[k]][:, :2])
        miss = ~rr["hit"]
        L68 = cam["o"] + rr["d"] * np.where(miss, 0.0, rr["t"])[:, None]
        if miss.any():
            yy, xx = np.mgrid[0:IMG, 0:IMG]
            full = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
            rf = prn.cast(scene, cam, full)
            hp = full[rf["hit"]]
            jn = np.linalg.norm(hp[None] - P[loc[k]][miss, None, :2], axis=2).argmin(1)
            jj = np.flatnonzero(rf["hit"])[jn]
            L68[miss] = cam["o"] + rf["d"][jj] * rf["t"][jj][:, None]
        t1 = time.perf_counter()
        L7 = L68[list(pc.LMK7)]
        crop = pm.crop(V, L7, prr.NOW_R)
        t2 = time.perf_counter()
        surf = pm.Surf(V, F)
        t3 = time.perf_counter()
        rec(rows, "now_det", "mesh", S["topo"][k], item_of(S, k), r, "cpu", retroproiezione=t1 - t0, ritaglio=t2 - t1,
            superficie_A=t3 - t2)
        M[k] = (L68, L7, crop, surf)
    with np.load(prn.prep_path(VIEW, "det"), allow_pickle=True) as z:
        L_old = z["L68"]
    ck = {"L68_vs_prep_det_mm": maxdiff(np.stack([M[k][0] for k in S["meshes"]]), L_old[S["meshes"]])}
    with np.load(prn.NWORK / "det" / VIEW / "lmk2d.npz") as z:          # 2D landmarks of the matrix
        ck["lmk2d_vs_pr_noise_px"] = maxdiff(P, z["P"][S["meshes"]])
    got, ref, split, whole = [], [], [], []
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            ph = {"procrustes": 0.0, "icp_now": 0.0, "distanza": 0.0}
            e = []
            for x, y in ((pa, pb), (pb, pa)):                          # A = x (predicted), B = y (reference)
                LA, LB, Bc, surf = M[x][1], M[y][1], M[y][2], M[x][3]
                t0 = time.perf_counter()
                tf = pm.procrustes(LB, LA, scaling=True)
                t1 = time.perf_counter()
                (sig, Q, tau), _ = pm.now_icp(surf, Bc, 1.0, tf["rotation"], tf["translation"], with_scale=False)
                t2 = time.perf_counter()
                e.append(float(pm.scan_to_mesh(surf, Bc, sig, Q, tau).mean()))
                t3 = time.perf_counter()
                ph["procrustes"] += t1 - t0
                ph["icp_now"] += t2 - t1
                ph["distanza"] += t3 - t2
                if r == 0:
                    split.append(e[-1])
                    whole.append(pm.now_pair(surf, LA, Bc, LB, metrical=True)["mean"])
            rec(rows, "now_det", "coppia", typ, pair_item(S, pa, pb), r, "cpu", **ph)
            if r == 0:
                got.append(sum(e) / 2)
    with np.load(pc.PLUGIN_ROOT / "now_metrical" / "lmk_det" / f"{VIEW}.npz") as z:
        Dm = np.asarray(z["D_mm"], np.float64)
    ref = [Dm[pa, pb] for pa, pb, _ in S["pairs"]]
    ck.update(now_det_mm_vs_plugin_lmk_det=maxdiff(got, ref), now_spezzata_vs_now_pair=maxdiff(split, whole),
              versi_per_coppia=2)
    write_part(a.out, "now", rows, ck)


def detcheck(a) -> None:
    """2D landmarks of ``cc_detect.py`` (one thread) against ``pr_noise_detect.py --dir`` on the same renders (default
    threads, run by cc.sbatch after the measurements on the first renders, ``det_check`` of ``cc_detect.py``)."""
    with np.load(a.work / "det" / "lmk2d_cc.npz") as y, np.load(a.work / "det_check" / "lmk2d.npz") as z:
        n = len(z["P"])
        ck = {"render": n, "lmk2d_cc_vs_pr_noise_detect_same_render_px": maxdiff(y["P"][:n], z["P"]),
              "fallback_equal": bool(np.array_equal(y["fallback"][:n], z["fallback"]))}
    write_part(a.out, "detcheck", [], ck)


# ------------------------------------------------------------------------------------------- ours

def ops(a) -> None:
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO / "v2_work" / "potential"))
    sys.path.insert(0, str(TRAINER / "tools"))
    import areanorm_operators as ao
    import build_scale_table as bst
    S = load_sample(a.out)
    u = float(json.loads(bst.FRAMES.read_text())["domains"][VIEW]["u"])
    out = a.work / "ops"
    out.mkdir(parents=True, exist_ok=True)
    rows, area = [], {}
    for r in range(a.reps + 1):
        for k in S["timed"]:                                           # only the timed ones enter the forward
            p = S["path"][k]
            t0 = time.perf_counter()
            V, F = ao.load_mesh(p)
            t1 = time.perf_counter()
            A = ao.total_area(V, F)                                    # lines of areanorm_operators.main
            Vn = (V - V.mean(0)) / np.sqrt(A)
            _, mass, L, evals, evecs, gX, gY = ao.compute_operators(torch.tensor(Vn, dtype=torch.float32),
                                                                    torch.tensor(F, dtype=torch.int32), k_eig=128)
            t2 = time.perf_counter()
            ao.save_npz(out / p.name, Vn, F, mass, L, evals, evecs, gX, gY)
            t3 = time.perf_counter()
            area[k] = u ** 2 * bst.total_area(V, F)
            t4 = time.perf_counter()
            rec(rows, "nostro", "mesh", S["topo"][k], item_of(S, k), r, "cpu", caricamento=t1 - t0,
                operatori=t2 - t1, scrittura_operatori=t3 - t2, tabella_scala=t4 - t3)
    with np.load(SCALE_TABLE) as z:
        tab = dict(zip([str(x) for x in z["names"]], z["area_mm2"].astype(np.float64)))
    ck = {"area_mm2_vs_tabella": maxdiff([area[k] for k in S["timed"]], [tab[S["path"][k].name] for k in S["timed"]])}
    write_part(a.out, "ops", rows, ck)


def ops_gpu(a, S: dict, out: Path, meth: str = "nostro_gpu", eig: str = "bk") -> tuple[list, dict]:
    """Operators on GPU, E10 path: ``gpu_ops.prepare`` (the lines of ``ops_areanorm``: centre and area 1) and
    ``gpu_ops.compute_batch(method=eig)`` one mesh at a time (B = 1, latency), k 128, then the npz like the CPU pipeline.
    ``bk``: default options (bs 16, m = max(4k, k + 256), tol 1e-5, 8 host threads for the cuDSS reordering).
    ``bk32``: the eigenvectors of the data path (``v3_work/stream/gpu_eig.eig_bk32``, gate and fp64 fallback), m x m eigh
    on the CPU like ``gpu_producer.gs_batch_coords`` (``cpu_eigh``), fp64 solve on the up60k meshes and fp32 elsewhere, new cuDSS
    cache for every mesh (symbolic analysis redone, no reuse across meshes) and closed within the time; TF32 off
    only around ``compute_batch`` (the forward keeps the TF32 of the container, as in the main measurement). Counted
    the fallbacks to the fp64 solves (two passes in the time) and the TF32 guard (fp64 basis)."""
    import torch
    sys.path.insert(0, str(E10))
    sys.path.insert(0, str(TRAINER / "tools"))
    import build_scale_table as bst
    import gpu_ops
    from potential_operators import load_mesh
    if eig == "bk32":
        sys.path.insert(0, str(REPO / "v3_work" / "stream"))
        import gpu_eig

        def bk32_once(geo, k, stats, cache, key, solve_dtype):
            """Producer path with TF32 protection and gate on the per-vector relative residual
            ||S x_i - theta_i x_i|| / |theta_i|: threshold 1e-4 and fallback to the fp64 solves if it does not pass."""
            return gpu_eig.eig_bk32(geo, k, solve_dtype=solve_dtype, cache=cache, key=key, stats=stats, cpu_eigh=True)

        gpu_ops.EIG["bk32"] = bk32_once
    u = float(json.loads(bst.FRAMES.read_text())["domains"][VIEW]["u"])
    dev = torch.device("cuda")
    out.mkdir(parents=True, exist_ok=True)
    rows, conv, res, fb, rip, guard = [], [], [], 0, 0, 0
    for r in range(a.reps + 1):
        for k in S["timed"]:
            p = S["path"][k]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            m = gpu_ops.prepare(p)
            t1 = time.perf_counter()
            st, cache = {}, {}
            opts = {"stats": st}
            if eig == "bk32":
                opts.update(cache=cache, key="mesh", solve_dtype=torch.float64 if S["topo"][k] == "up60k" else None)
            prec = torch.get_float32_matmul_precision()
            if eig == "bk32":
                torch.set_float32_matmul_precision("highest")             # = allow_tf32 False, also with the override
            try:
                o = gpu_ops.compute_batch([m], 128, eig, dev, eig_opts=opts)[0]
            finally:
                torch.set_float32_matmul_precision(prec)
            if cache:
                gpu_eig.close_cache(cache)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            gpu_ops.save_npz(o, out / p.name)
            t3 = time.perf_counter()
            V, F = load_mesh(p)                                          # already read in prepare: not timed
            t4 = time.perf_counter()
            bst.total_area(V, F) * u ** 2
            t5 = time.perf_counter()
            rec(rows, meth, "mesh", S["topo"][k], item_of(S, k), r, "cpu", caricamento=t1 - t0,
                scrittura_operatori=t3 - t2, tabella_scala=t5 - t4)
            rec(rows, meth, "mesh", S["topo"][k], item_of(S, k), r, "gpu", operatori_gpu=t2 - t1)
            # bk32: max_i ||S x_i - theta_i x_i|| / |theta_i| (bk is in A); "converging" = <= RES_FALLBACK (1e-4)
            res.append(float(st.get("max_res_rel", st.get("res_s", np.nan))))
            conv.append(bool(st["converged"]) if "converged" in st else res[-1] <= gpu_eig.RES_FALLBACK)
            fb += st.get("eigh_cpu_s", 0.0)
            rip += "fallback_res" in st
            guard += bool(st.get("tf32_guard"))
    ck = {f"{eig}_convergenti": int(sum(conv)), f"{eig}_chiamate": len(conv), f"{eig}_max_res_rel": float(np.nanmax(res)),
          "cudss": "nvidia-cudss-cu12 0.8.0.10 (.venv_e10)"}
    if eig == "bk32":
        ck.update(bk32_min_res_rel=float(np.nanmin(res)), bk32_eigh_cpu_s_medio=fb / len(res),
                  bk32_soglia_res=gpu_eig.RES_FALLBACK, bk32_ripieghi_fp64=rip, bk32_guardia_tf32=guard)
    return rows, ck


def form_cal(Z: np.ndarray) -> np.ndarray:
    """Calibrated d_F of factorized_s1234 (c_median and dp_per_unit of ``CALIB``) on all the pairs i < j of the rows of Z
    [log s, u], like ``fact_paired.distances``."""
    import csv
    r = next(x for x in csv.DictReader(open(CALIB)) if x["key"] == "factorized_s1234")
    c, dpu = float(r["c_median"]), float(r["dp_per_unit"])
    iu, ju = np.triu_indices(len(Z), 1)
    s = np.exp(Z[:, 0])
    dp = np.linalg.norm(Z[iu, 1:] - Z[ju, 1:], axis=1) * dpu
    return np.sqrt((s[iu] - s[ju]) ** 2 + s[iu] * s[ju] * (c * dp) ** 2)


def ours(a) -> None:
    import torch
    torch.set_num_threads(1)
    meth, step, ops_name, eig = OPS_SRC[a.ops_src]
    gpu = eig is not None
    S = load_sample(a.out)
    ops_dir = a.work / ops_name
    rows, ck = ops_gpu(a, S, ops_dir, meth, eig) if gpu else ([], {})
    os.environ.update(FORMA_V3_FACTORIZED_OUT="full", FORMA_EVAL_SCENARIOS="clean", FORMA_V3_SCALE_TABLES=str(SCALE_TABLE))
    sys.path.insert(0, str(TRAINER))
    sys.path.insert(0, str(EXPERIMENTS / "ava256"))
    import eval_v3
    from conf_embed import ARGS                                         # the arguments of d3_embed.sbatch
    _, cargs = eval_v3._ckpt_args(["--model_path", str(CKPT)])
    import robustness.model_helpers  # noqa: F401
    import robustness.data_utils  # noqa: F401
    eval_v3.install(cargs)
    pert = REPO / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic" / "perturbated"
    sys.path.insert(0, str(pert))
    sys.path.insert(0, str(pert.parent))
    import compare_model_vs_chamfer_topology_breakdown as bd
    base = bd.base
    names = a.work / "names.npz"                                        # like conf_embed stage: only the names
    subj = sorted({S["subj"][k] for k in S["timed"]})
    np.savez(names, names=np.asarray(subj), D_orig=np.zeros((len(subj), len(subj))))
    sys.argv = ["cc", "--model_path", str(CKPT), "--data_dir", str(ops_dir), "--dist_npz", str(names), *ARGS]
    cli = bd.parse_args()
    _, ckpt = base._resolve_run_dir_and_checkpoint(cli.model_path, selector=str(cli.checkpoint_selector))
    margs = base._resolve_runtime_args(cli, base.merge_run_args(ckpt, explicit_config_json=cli.config_json))
    base.seed_everything(int(margs.seed))
    device = base._resolve_device(cli.device)
    if device.type != "cuda":
        raise SystemExit("ours: the GPU is needed")
    dataset = base.GTReadyDataset(margs.data_dir)
    model = base.build_model(args=margs, device=device)
    model.load_state_dict(base.load_checkpoint_bundle(ckpt)["state_dict"], strict=True)
    model.eval()
    by_name = {S["path"][k].name: k for k in S["timed"]}
    files = [Path(f).name for f in dataset.files]
    if sorted(files) != sorted(by_name):
        raise SystemExit("ours: operators different from the timed meshes")
    Z = {}
    with torch.no_grad():
        for r in range(a.reps + 1):
            for idx, fn in enumerate(files):
                k = by_name[fn]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                smp = dataset[idx]
                t1 = time.perf_counter()
                sd = base.sample_to_device(smp, device=device)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                z, _ = base.forward_model(model=model, sample_dict=sd, V_in=sd["verts"], return_gate_info=False,
                                          add_noise=False)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                rec(rows, meth, "mesh", S["topo"][k], item_of(S, k), r, "cpu", lettura_operatori=t1 - t0)
                rec(rows, meth, "mesh", S["topo"][k], item_of(S, k), r, "gpu", trasferimento=t2 - t1, forward=t3 - t2)
                if r == 0:
                    Z[k] = z.squeeze(0).double().cpu().numpy()
    Zs = np.stack([Z[k] for k in S["timed"]])
    np.savez(a.work / f"Z_{step}.npz", Z=Zs, timed=np.asarray(S["timed"]))
    if gpu:                                                             # GPU against CPU operators, same job
        with np.load(a.work / "Z_ours.npz") as z:
            Zc = z["Z"]
        iu, ju = np.triu_indices(len(Zs), 1)
        du = lambda X: np.linalg.norm(X[iu, 1:] - X[ju, 1:], axis=1)   # noqa: E731  (d_P up to dp_per_unit)
        dz = maxdiff(Zs, Zc)
        ck.update(Z_gpu_vs_cpu=dz, tolleranza_Z=TOL_Z_GPU, entro_tolleranza=bool(dz["max_abs"] <= TOL_Z_GPU),
                  distanze_u_gpu_vs_cpu=maxdiff(du(Zs), du(Zc)), log_s_gpu_vs_cpu=maxdiff(Zs[:, 0], Zc[:, 0]),
                  distanza_u_minima_cpu=float(du(Zc).min()))
    for tag, p in (("Z_vs_shakedown_L40S", EMB_L40S), ("Z_vs_sviluppo_A100", EMB_DEV)):
        with np.load(p, allow_pickle=True) as e:
            pos = {(str(s), str(t)): n for n, (s, t) in enumerate(zip(e["subjects"], e["topologies"]))}
            ref = np.stack([np.asarray(e["Z"][pos[(S["subj"][k], S["topo"][k])]], np.float64) for k in S["timed"]])
        ck[tag] = maxdiff(Zs, ref)
        if tag == "Z_vs_sviluppo_A100":                                 # cal. d_F against that of the embeddings of the paper
            same = np.asarray([S["subj"][k] for k in S["timed"]])
            iu, ju = np.triu_indices(len(Zs), 1)
            dref = form_cal(ref)
            ck["dF_cal_vs_sviluppo_A100"] = maxdiff(form_cal(Zs), dref)
            ck["dF_cal_sviluppo_mediana_identita_different"] = float(np.median(dref[same[iu] != same[ju]]))
    write_part(a.out, step, rows, ck, {"checkpoint": str(ckpt.relative_to(REPO)), "args": list(ARGS)})


def points(a) -> None:
    """Point arm WITHOUT operators (``--ckpt``, dgcnn_pure / pointnet_pure, experiments/backbone_ablation/PLAN_v2.md): per
    mesh reading, global frame without operators (X = (V - mean of the vertices) u R_d^T / L0: the file is in the units of the
    domain, u and R_d from frames.json like the scale table, check ``area_mm2_vs_tabella`` of ``ops``; the centre does not
    matter, the model recentres on the barycentre of the surface), sampling of the points and forward, on CPU with one thread
    (method ``<arm>_cpu``) and on GPU (``<arm>_gpu``, plus the transfer). Checks: embeddings against the
    serving frame (centre with the smooth weights from the operators of ``compute_operators``, computed here and not
    timed) and GPU against CPU. At the end the per-mesh summary next to ``nostro`` if ``ops``/``ours`` are in --out."""
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO / "v2_work" / "potential"))
    sys.path.insert(0, str(TRAINER / "tools"))
    sys.path.insert(0, str(TRAINER))
    import areanorm_operators as ao
    import build_scale_table as bst
    import factorized_v3 as fz
    import global_v3
    from model_v3 import build_model_v3
    S = load_sample(a.out)
    u = float(json.loads(bst.FRAMES.read_text())["domains"][VIEW]["u"])
    R = global_v3.rotations()[VIEW]
    pack = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cargs = argparse.Namespace(**pack["args"])
    bb = str(getattr(cargs, "backbone", "diffusionnet"))
    if not bb.endswith("_pure"):
        raise SystemExit(f"points: {a.ckpt} is {bb}, not a _pure arm")
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    models = {}
    for d in devs:
        m = build_model_v3(cargs, torch.device(d))
        m.load_state_dict(pack["state_dict"], strict=True)
        fz.set_output(m.eval(), "full")
        models[d] = m
    L0 = float(cargs.global_unit_mm)
    sync = lambda d: torch.cuda.synchronize() if d == "cuda" else None    # noqa: E731
    rows, Z = [], {d: {} for d in devs}
    with torch.no_grad():
        for r in range(a.reps + 1):
            for k in S["timed"]:
                it, topo = item_of(S, k), S["topo"][k]
                t0 = time.perf_counter()
                V, F = ao.load_mesh(S["path"][k])
                t1 = time.perf_counter()
                Vt = torch.as_tensor(V, dtype=torch.float32)
                X = global_v3.apply(Vt, Vt.double().mean(0, keepdim=True), u, R, L0)
                Ft = torch.as_tensor(np.asarray(F), dtype=torch.int64)
                t2 = time.perf_counter()
                for d in devs:
                    m = models[d]
                    sync(d)
                    t3 = time.perf_counter()
                    Xd, Fd = X.to(d), Ft.to(d)
                    sync(d)
                    t4 = time.perf_counter()
                    P = m.sample_points(Xd, Fd, None, None)
                    sync(d)
                    t5 = time.perf_counter()
                    z = m.embed_points(P.unsqueeze(0), add_noise=False)
                    sync(d)
                    t6 = time.perf_counter()
                    meth = f"{bb}_{'gpu' if d == 'cuda' else 'cpu'}"
                    rec(rows, meth, "mesh", topo, it, r, "cpu", caricamento=t1 - t0, cornice=t2 - t1)
                    ph = dict(campionamento=t5 - t4, forward=t6 - t5)
                    if d == "cuda":
                        ph["trasferimento"] = t4 - t3
                    rec(rows, meth, "mesh", topo, it, r, "gpu" if d == "cuda" else "cpu", **ph)
                    if r == 0:
                        Z[d][k] = z.squeeze(0).double().cpu().numpy()
        Zsrv = []                                                       # serving frame (operators), not timed
        for k in S["timed"]:
            V, F = ao.load_mesh(S["path"][k])
            Vn = (V - V.mean(0)) / np.sqrt(ao.total_area(V, F))
            Vn_t, F_t = torch.tensor(Vn, dtype=torch.float32), torch.tensor(F, dtype=torch.int32)
            _, mass, _, _, evecs, _, _ = ao.compute_operators(Vn_t, F_t, k_eig=128)
            c, f = global_v3.frame_params(Vn_t, F_t, mass, evecs, u ** 2 * bst.total_area(V, F), "smooth")
            Xs = global_v3.apply(Vn_t, c, f, R, L0)
            Zsrv.append(models["cpu"](Xs, mass, None, None, evecs, F_t, None, None, add_noise=False)
                        .squeeze(0).double().numpy())
    Zc = np.stack([Z["cpu"][k] for k in S["timed"]])
    ck = {"Z_senza_operatori_vs_cornice_servizio": maxdiff(Zc, np.stack(Zsrv))}
    if "cuda" in devs:
        ck["Z_gpu_vs_cpu"] = maxdiff(np.stack([Z["cuda"][k] for k in S["timed"]]), Zc)
    np.savez(a.work / f"Z_points_{bb}.npz", Z=Zc, timed=np.asarray(S["timed"]))
    write_part(a.out, f"points_{bb}", rows, ck, {"checkpoint": str(Path(a.ckpt).resolve())})
    # per-mesh summary: median of the rounds per element and phase, sum of the phases per device, median across the meshes
    allrows = [x for q in sorted((a.out / "parts").glob("*.json")) if q.stem in ("ops", "ours") or q.stem.startswith("points_")
               for x in json.loads(q.read_text())["rows"]]
    per = {}
    for x in allrows:
        if x["rep"] > 0:
            per.setdefault((x["method"], x["item"], x["dev"], x["phase"]), []).append(x["s"])
    tot = {}
    for (m, it, d, _), v in per.items():
        tot.setdefault((m, d), {}).setdefault(it, 0.0)
        tot[(m, d)][it] += float(np.median(v))
    lines = ["| method | device | median per mesh | IQR | meshes |", "|---|---|---|---|---|"]
    for (m, d), v in sorted(tot.items()):
        st = stats(list(v.values()))
        lines.append(f"| {m} | {d} | {fmt(st['median'])} | {fmt(st['p25'])} - {fmt(st['p75'])} | {st['n']} |")
    (a.out / f"points_{bb}.md").write_text(f"# Cost per mesh, {bb} without operators ({env_info()['host']})\n\n"
                                           + "\n".join(lines) + f"\n\nControlli: {json.dumps(ck)}\n")
    print("\n".join(lines), flush=True)


def cmp(a) -> None:
    """d_F and d_P of ``fact_paired.distances`` on all the pairs of N meshes (vectors taken from the embeddings of the acceptance test,
    drawn with replacement: the cost does not depend on the values)."""
    sys.path.insert(0, str(TRAINER / "tools"))
    import fact_paired as fp
    with np.load(EMB_L40S, allow_pickle=True) as e:
        Z0 = np.asarray(e["Z"], np.float64)
    rows = []
    for r in range(a.reps + 1):                                         # fixed cost of a call (checkpoint)
        t0 = time.perf_counter()
        fp.distances(Z0, np.asarray([0]), np.asarray([1]), CKPT)
        rec(rows, "nostro", "blocco", "chiamata", "1 coppia", r, "cpu", chiamata_1_coppia=time.perf_counter() - t0)
    one = fp.distances(Z0, *np.triu_indices(60, 1), CKPT)
    rng = np.random.default_rng(SEED)
    for N in a.n_cmp:
        Zn = Z0[rng.integers(len(Z0), size=N)]
        for r in range(a.reps + 1):
            t0 = time.perf_counter()
            iu, ju = np.triu_indices(N, 1)
            t1 = time.perf_counter()
            for c in range(0, len(iu), CMP_CHUNK):
                d = fp.distances(Zn, iu[c:c + CMP_CHUNK], ju[c:c + CMP_CHUNK], CKPT)
            t2 = time.perf_counter()
            rec(rows, "nostro", "blocco", f"N={N}", f"{len(iu)} coppie", r, "cpu", indici=t1 - t0, confronti=t2 - t1)
            del iu, ju, d
            print(f"[cc] cmp N={N} round {r}: {t2 - t1:.2f} s", flush=True)
    # check: in blocks = in a single call (on the first 60 meshes)
    iu, ju = np.triu_indices(60, 1)
    blk = {k: np.concatenate([fp.distances(Z0, iu[c:c + 500], ju[c:c + 500], CKPT)[k] for c in range(0, len(iu), 500)])
           for k in ("form", "shape")}
    ck = {f"{k}_a_blocchi_vs_intera": maxdiff(blk[k], one[k]) for k in ("form", "shape")}
    write_part(a.out, "cmp", rows, ck, {"chunk": CMP_CHUNK, "n_cmp": list(a.n_cmp), "Z_dim": int(Z0.shape[1])})


# ------------------------------------------------------------------------------------------- ULRSSM

def ulrssm(a) -> None:
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ULR))
    import ulr_eval as UE
    U = UE.U
    S = load_sample(a.out)
    v = U.view(VIEW)
    for k in S["meshes"]:
        if Path(v["items"][k][2]).resolve() != S["path"][k].resolve():
            raise SystemExit("ulrssm: view with meshes different from the sample")
    cache = a.work / "ulr"
    for r in range(a.reps + 1):                                        # get_operators wants the folder to exist
        (cache / f"r{r}").mkdir(parents=True, exist_ok=True)
    rows, R = [], {}
    UE._P.update(view=v, cache=str(cache / "r0"))                      # round 0 (excluded): all the meshes, in parallel
    with mp.get_context("fork").Pool(a.pool) as pool:
        for k, res in pool.imap(UE._prep, S["meshes"], chunksize=1):
            if not isinstance(res, dict):
                raise SystemExit(f"ulrssm: mesh {k} failed: {res}")
            R[(0, k)] = res
    for r in range(1, a.reps + 1):                                     # timed rounds: new cache at every round
        UE._P["cache"] = str(cache / f"r{r}")
        for k in S["timed"]:
            t0 = time.perf_counter()
            _, res = UE._prep(k)
            w = time.perf_counter() - t0
            R[(r, k)] = res
            rec(rows, "ulrssm", "mesh", S["topo"][k], item_of(S, k), r, "cpu", operatori=res["prep_s"],
                caricamento_e_scalari=w - res["prep_s"])
    device = torch.device("cuda")
    net, input_type = UE.U.load_net(ULR_CKPT, device, str(cache / "r0"))
    G = {}
    for r in range(a.reps + 1):
        for k in (S["meshes"] if r == 0 else S["timed"]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = UE.on_gpu(net, R[(r, k)], str(cache / f"r{r}"), v["cs_ref"], device)
            torch.cuda.synchronize()
            w = time.perf_counter() - t0
            rec(rows, "ulrssm", "mesh", S["topo"][k], item_of(S, k), r, "gpu", feature=g["feat_s"])
            rec(rows, "ulrssm", "mesh", S["topo"][k], item_of(S, k), r, "cpu", operatori_da_cache=w - g["feat_s"])
            if r == 0:
                G[k] = g
    got = []
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            d = U.pair_rms(G[pa], G[pb])
            torch.cuda.synchronize()
            rec(rows, "ulrssm", "coppia", typ, pair_item(S, pa, pb), r, "gpu", mappe_e_distanza=time.perf_counter() - t0)
            if r == 0:
                got.append(d[0])
    with np.load(U.OUT / "faces_xyz" / f"{VIEW}.npz") as z:
        Dm = np.asarray(z["D_pair_fr"], np.float64)
    ck = {"d_pair_fr_vs_plugin_faces_xyz": maxdiff(got, [Dm[pa, pb] for pa, pb, _ in S["pairs"]]),
          "input_type": input_type}
    write_part(a.out, "ulrssm", rows, ck, {"checkpoint": str(ULR_CKPT.relative_to(REPO)), "pool_giro0": a.pool})


# ------------------------------------------------------------------------------------------- report

def per_item(df):
    """Per element and phase: median of the timed rounds (round 0 excluded)."""
    t = df[df["rep"] > 0]
    return t.groupby(["method", "level", "group", "item", "dev", "phase"], as_index=False)["s"].median()


def stats(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"n": len(x), "median": float(np.median(x)), "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75)), "mean": float(x.mean())}


def fmt(s: float) -> str:
    """Seconds in readable units."""
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.1f} ms"
    if s >= 1e-6:
        return f"{s * 1e6:.2f} us"
    return f"{s * 1e9:.1f} ns"


def fmt_h(s: float) -> str:
    if s >= 86400 * 2:
        return f"{s / 86400:,.1f} days"
    if s >= 3600:
        return f"{s / 3600:,.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s"


def report(a) -> None:
    import pandas as pd
    parts = {p.stem: json.loads(p.read_text()) for p in sorted((a.out / "parts").glob("*.json"))}
    S = parts.pop("sample")
    rows = [r for p in parts.values() for r in p["rows"]]
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "tempi.csv", index=False)
    it = per_item(df)
    # summary per phase and totals per element (sum of the phases, per device and overall)
    tot = it.groupby(["method", "level", "group", "item", "dev"], as_index=False)["s"].sum()
    tot["phase"] = "totale_" + tot["dev"]
    tot_all = it.groupby(["method", "level", "group", "item"], as_index=False)["s"].sum()
    tot_all["phase"], tot_all["dev"] = "totale", "cpu+gpu"
    allp = pd.concat([it, tot, tot_all], ignore_index=True)
    syn = []
    for (m, lv, ph, dev), g in allp.groupby(["method", "level", "phase", "dev"]):
        for grp, gg in list(g.groupby("group")) + [("tutti", g)]:
            if lv == "blocco" and grp == "tutti":
                continue
            syn.append({"method": m, "level": lv, "phase": ph, "dev": dev, "group": grp, **stats(gg["s"])})
    syn = pd.DataFrame(syn)
    syn.to_csv(a.out / "sintesi.csv", index=False)

    def cell(m, lv, ph, grp="tutti"):
        r = syn[(syn.method == m) & (syn.level == lv) & (syn.phase == ph) & (syn.group == grp)]
        return r.iloc[0] if len(r) else None

    def mean_of(m, lv, ph):
        r = cell(m, lv, ph)
        return float(r["mean"]) if r is not None else 0.0

    # extrapolation: N meshes, N(N-1)/2 pairs; per mesh and per pair the MEAN across the elements (estimate of a sum)
    cmp_med = {}                                    # pair indices + comparisons, median of the rounds
    b = it[(it.method == "nostro") & (it.level == "blocco") & it.phase.isin(["indici", "confronti"])]
    for grp, g in b.groupby("group"):
        cmp_med[int(grp.split("=")[1])] = float(g["s"].sum())
    sc = []
    for N in N_CMP:
        P = N * (N - 1) / 2
        for m in METHODS:
            if m not in set(it.method):
                continue
            cpu = N * mean_of(m, "mesh", "totale_cpu") + P * mean_of(m, "coppia", "totale_cpu")
            gpu = N * mean_of(m, "mesh", "totale_gpu") + P * mean_of(m, "coppia", "totale_gpu")
            if m == "nostro":
                cpu += cmp_med.get(N, np.nan)
            sc.append({"N": N, "pairs": int(P), "method": m, "cpu_core_s": cpu, "gpu_s": gpu,
                       "wall_s_16core_1gpu": cpu / CORES_REF + gpu})
    sc = pd.DataFrame(sc)
    ours_wall = sc[sc.method == "nostro"].set_index("N")["wall_s_16core_1gpu"]
    sc["ratio_vs_nostro"] = [r.wall_s_16core_1gpu / ours_wall.get(r.N, np.nan) for r in sc.itertuples()]
    sc.to_csv(a.out / "scale.csv", index=False)

    env = {k: p["env"] for k, p in parts.items()}
    L = ["# Cost per comparison: our encoder against the per-pair protocols", "",
         "Generated by `experiments/cost_comparison/cc.py report` (definitions in the docstring of `cc.py`). Times MEASURED in "
         "this session; the last table is a linear extrapolation from the measured times.", "",
         "## Protocol", "",
         f"- Meshes: HIFI3D (view of the matrix), topologies {', '.join(TOPOS)}. Pairs: {S['n_pairs_per_type']} per type "
         f"({', '.join(f'{x}-{y}' for x, y in TYPES)}), {len(S['pairs'])} in total, different subjects, drawn with seed "
         f"{S['seed']} from the subsample of `pr_noise.subsample` (where the values of all methods exist). Times per "
         f"mesh on {S['n_mesh_per_topology']} meshes per topology among those of the pairs.",
         f"- Repetitions: 1 warm-up round excluded + {int(df['rep'].max())} timed; per element the "
         "median of the rounds, then median [IQR p25-p75] across the elements.",
         "- CPU with ONE thread per process (core-seconds); GPU with `torch.cuda.synchronize`. During the measurement up to "
         "~7 single-threaded processes run in parallel on the cores of the job (same conditions for all methods).",
         "- One pair of the NoW protocols = both directions (A predicted, B reference), like the matrix; ICP and NICP = one "
         "direction, like the matrix; ULRSSM = maps in both directions (`pair_rms`).", ""]
    e0 = next(iter(env.values()))
    gpu = next((e.get("gpu") for e in env.values() if e.get("gpu")), "-")
    L += ["## Hardware", "", f"- Node `{e0['host']}`, job {e0['job']}; CPU: {e0['cpu']}; cores of the job: "
          f"{e0['cores_job']}; GPU: {gpu}; threads: OMP/MKL/OpenBLAS = {e0['threads']['OMP_NUM_THREADS']}, torch 1, "
          "onnxruntime 1.", ""]
    phase_order = {"nostro": ["caricamento", "operatori", "scrittura_operatori", "tabella_scala", "lettura_operatori",
                              "trasferimento", "forward"],
                   "icp": ["caricamento"], "nicp": ["caricamento"],
                   "now_det": ["caricamento", "render", "scrittura_png", "lettura_png", "rilevamento", "ripiego",
                               "retroproiezione", "ritaglio", "superficie_A"],
                   "ulrssm": ["caricamento_e_scalari", "operatori", "operatori_da_cache", "feature"]}
    pair_order = {"icp": ["campionamento", "allineamento_rigido", "distanza"],
                  "nicp": ["campionamento", "allineamento_rigido", "allineamento_nonrigido", "distanza"],
                  "now_det": ["procrustes", "icp_now", "distanza"], "ulrssm": ["mappe_e_distanza"]}

    def row(m, lv, ph, groups):
        cells = []
        for g in groups:
            c = cell(m, lv, ph, g)
            cells.append(f"{fmt(c['median'])} [{fmt(c['p25'])}, {fmt(c['p75'])}]" if c is not None else "-")
        dev = syn[(syn.method == m) & (syn.level == lv) & (syn.phase == ph)]["dev"]
        return f"| {m} | {ph} | {dev.iloc[0] if len(dev) else '-'} | " + " | ".join(cells) + " |"

    L += ["## Per mesh (once per mesh: landmarks, operators, embedding)", "",
          "median [IQR] per mesh. `totale` = sum of the phases.", "",
          "| method | phase | dev. | original | down8k | up60k | all |", "|---|---|---|---|---|---|---|"]
    groups = list(TOPOS) + ["tutti"]
    for m in METHODS:
        for ph in phase_order.get(m, []) + ["totale_cpu", "totale_gpu", "totale"]:
            if cell(m, "mesh", ph) is not None:
                L.append(row(m, "mesh", ph, groups))
    L += ["", "## Per pair", "", "median [IQR] per unordered pair.", "",
          "| method | phase | dev. | " + " | ".join(f"{x}-{y}" for x, y in TYPES) + " | all |",
          "|---|---|---|---|---|---|---|"]
    tgroups = [f"{x}-{y}" for x, y in TYPES] + ["tutti"]
    for m in METHODS:
        for ph in pair_order.get(m, []) + ["totale_cpu", "totale_gpu", "totale"]:
            if cell(m, "coppia", ph) is not None:
                L.append(row(m, "coppia", ph, tgroups))
    L += ["", "### Ours: comparisons between vectors (`fact_paired.distances`, d_F and d_P), all the pairs of N meshes, CPU with "
          "one thread", "", "| N | pairs | time (median of the rounds) | per pair |", "|---|---|---|---|"]
    for N in sorted(cmp_med):
        P = N * (N - 1) // 2
        L.append(f"| {N:,} | {P:,} | {fmt(cmp_med[N])} | {fmt(cmp_med[N] / P)} |")
    c1 = cell("nostro", "blocco", "chiamata_1_coppia", "chiamata")
    if c1 is not None:
        L += ["", f"Fixed cost of a call (rereads the checkpoint): {fmt(c1['median'])}; the blocks are of "
              f"{CMP_CHUNK:,} pairs, so it is included once per block."]
    L += ["", "## Per isolated pair (the two meshes from scratch + the pair)", "",
          "mean per mesh x 2 + mean per pair (for ours: 2 embeddings + 1 comparison from the block N = 10,000).", "",
          "| method | CPU (core-s) | GPU (s) |", "|---|---|---|"]
    for m in METHODS:
        if m not in set(it.method):
            continue
        cpu = 2 * mean_of(m, "mesh", "totale_cpu") + mean_of(m, "coppia", "totale_cpu")
        gp = 2 * mean_of(m, "mesh", "totale_gpu") + mean_of(m, "coppia", "totale_gpu")
        if m == "nostro" and 10000 in cmp_med:
            cpu += cmp_med[10000] / (10000 * 9999 / 2)
        L.append(f"| {m} | {fmt(cpu)} | {fmt(gp)} |")
    L += ["", "## Scalability: all the pairs of N meshes (linear EXTRAPOLATION from the measured times)", "",
          "cost = N x (mean per mesh) + N(N-1)/2 x (mean per pair); for ours the comparisons are MEASURED on N "
          "meshes (table above), the embeddings extrapolated. Mean and not median: estimate of a sum. Estimated wall-clock "
          f"time = CPU core-s / {CORES_REF} (ideal parallelism on the {CORES_REF} cores of the measurement node) + GPU s "
          "(GPU in series, no overlap).", "",
          "| N | pairs | method | CPU (core-hours) | GPU (hours) | wall-clock, 16 cores + 1 GPU | x ours |",
          "|---|---|---|---|---|---|---|"]
    for r in sc.itertuples():
        x = f"{r.ratio_vs_nostro:,.2f}" if r.ratio_vs_nostro < 10 else f"{r.ratio_vs_nostro:,.0f}"
        L.append(f"| {r.N:,} | {r.pairs:,} | {r.method} | {r.cpu_core_s / 3600:,.3g} | {r.gpu_s / 3600:,.3g} | "
                 f"{fmt_h(r.wall_s_16core_1gpu)} | {x} |")
    L += ["", "## Reproduction checks", ""]
    for k, p in parts.items():
        L.append(f"- `{k}`: `{json.dumps(p['checks'])}`")
    L += ["", "## Environment per step", ""]
    for k, e in env.items():
        L.append(f"- `{k}`: {e['host']}, job {e['job']}, {e.get('gpu', 'no GPU')}, cores {e['cores_job']}, "
                 f"torch {e.get('torch', '-')} ({e.get('torch_threads', '-')} threads), {e['date']}")
    means = {m: {k: mean_of(m, lv, f"totale_{d}") for k, lv, d in (("mc", "mesh", "cpu"), ("mg", "mesh", "gpu"),
                                                                    ("pc", "coppia", "cpu"), ("pg", "coppia", "gpu"))}
             for m in METHODS if m in set(it.method)}
    for sub, src in (("gpu", "gpu"), ("gpu_bk32", "bk32")):          # GPU variants, each in its own folder
        if (a.out / sub / "parts" / f"{OPS_SRC[src][1]}.json").exists():
            L += gpu_section(a.out / sub, means, cmp_med, sc, src, e0["host"])
    (a.out / "results.md").write_text("\n".join(L) + "\n")
    print(f"[cc] report: {a.out / 'results.md'}", flush=True)


GPU_DESC = {
    "gpu": ("Operators on GPU", "E10 path (`experiments/evidence/e10_gpu_ops/gpu_ops.py`, `compute_batch(method=\"bk\")`: "
            "shift-invert with cuDSS + block Krylov, k 128, default options, one mesh at a time)"),
    "bk32": ("Operators on GPU, bk32 (data path)", "geometry of E10 and eigenvectors of the data path "
             "(`v3_work/stream/gpu_eig.eig_bk32`: shift-invert with cuDSS, Krylov basis and fp32 orthogonalization, "
             "fp64 Ritz, m x m eigh on the CPU like `gpu_producer.gs_batch_coords`; fp64 solve on the up60k meshes, fp32 elsewhere; "
             "gate on the per-vector residual and fallback to the fp64 solves if it does not pass; TF32 off only around the computation "
             "of the operators), k 128, one mesh at a time, new cuDSS factorization for every mesh "
             "(symbolic analysis included, no reuse across meshes)")}


def gpu_section(gout: Path, means: dict, cmp_med: dict, sc, src: str = "gpu", main_host: str = "") -> list:
    """Section of a GPU variant of ours (``ours --ops-src gpu|bk32``, parts in ``gout/parts``), the competitors and
    the comparisons between vectors REUSED from the main measurement (``means``, ``cmp_med``, ``sc``). Also writes
    ``gout/scale.csv`` (same format as ``scale.csv``, ratios against the GPU variant)."""
    import pandas as pd
    meth, step, _, eig = OPS_SRC[src]
    parts = {p.stem: json.loads(p.read_text()) for p in sorted((gout / "parts").glob("*.json")) if p.stem != "sample"}
    df = pd.DataFrame([r for p in parts.values() for r in p["rows"]])
    df.to_csv(gout / "tempi.csv", index=False)
    it = per_item(df)
    tot = it.groupby(["method", "level", "group", "item", "dev"], as_index=False)["s"].sum()
    tot["phase"] = "totale_" + tot["dev"]
    tot_all = it.groupby(["method", "level", "group", "item"], as_index=False)["s"].sum()
    tot_all["phase"], tot_all["dev"] = "totale", "cpu+gpu"
    allp = pd.concat([it, tot, tot_all], ignore_index=True)
    syn = []
    for (m, ph, dev), g in allp.groupby(["method", "phase", "dev"]):
        for grp, gg in list(g.groupby("group")) + [("tutti", g)]:
            syn.append({"method": m, "level": "mesh", "phase": ph, "dev": dev, "group": grp, **stats(gg["s"])})
    syn = pd.DataFrame(syn)
    syn.to_csv(gout / "sintesi.csv", index=False)

    def cell(m, ph, grp="tutti"):
        r = syn[(syn.method == m) & (syn.phase == ph) & (syn.group == grp)]
        return r.iloc[0] if len(r) else None

    ours = {"mc": cell(meth, "totale_cpu")["mean"], "mg": cell(meth, "totale_gpu")["mean"]}
    P10 = 10000 * 9999 / 2
    cmp_pair = cmp_med[10000] / P10                                     # core-s per comparison (main measurement)
    e = parts[step]["env"]
    ck = parts[step]["checks"]
    title, desc = GPU_DESC[src]
    node = (f"Same node as the main measurement (`{e['host']}`, {e.get('gpu', '-')})" if e["host"] == main_host else
            f"DIFFERENT node from the main measurement (`{e['host']}`, {e.get('gpu', '-')}, against `{main_host}`): "
            "CPU and GPU operators measured here in the same job, competitors from the main measurement")
    dfc = ck.get("dF_cal_vs_sviluppo_A100")
    L = ["", f"## {title}", "",
         f"Ours with the operators computed on GPU instead of CPU: {desc}; then the same npz, loader, forward and "
         f"comparisons. {node}, same sample (60 timed meshes, 20 per topology), job {e['job']}, "
         "steps in sequence without other processes. The times of the competitors and of the comparisons between vectors are NOT "
         "remeasured: they are those of the sections above. The cuDSS reordering uses up to 8 host threads: the "
         "`operatori_gpu` time is counted as GPU (wall-clock, in series).", "",
         f"Tolerance fixed before the measurement (`cc.TOL_Z_GPU`): max |Z_GPU - Z_CPU| <= {ck['tolleranza_Z']:g} on the "
         f"[s, u] embeddings of the 60 meshes, CPU operators recomputed in the same job. Outcome: max {ck['Z_gpu_vs_cpu']['max_abs']:.2e} "
         f"-> {'WITHIN' if ck['entro_tolleranza'] else 'OUTSIDE'} tolerance; distances between the u (1,770 pairs) max "
         f"{ck['distanze_u_gpu_vs_cpu']['max_abs']:.2e} (rel. {ck['distanze_u_gpu_vs_cpu']['max_rel']:.1e}), minimum "
         f"distance {ck['distanza_u_minima_cpu']:.3f}; log s max {ck['log_s_gpu_vs_cpu']['max_abs']:.1e}. CPU floor in the "
         f"same job (CPU operators recomputed against the acceptance test): {parts['ours']['checks']['Z_vs_shakedown_L40S']['max_abs']:.1e}; "
         f"GPU against the acceptance test: {ck['Z_vs_shakedown_L40S']['max_abs']:.1e}; GPU against the embeddings of the paper "
         f"(development, A100): {ck['Z_vs_sviluppo_A100']['max_abs']:.1e}"
         + (f", cal. d_F (1,770 pairs) max {dfc['max_abs']:.2e} (rel. {dfc['max_rel']:.1e}; median between different "
            f"identities {ck['dF_cal_sviluppo_mediana_identita_different']:.3f})" if dfc else "")
         + f". `{eig}` converging in {ck[f'{eig}_convergenti']}/{ck[f'{eig}_chiamate']} calls ("
         # two different measures: bk32 per vector (/|theta_i|), bk of E10 with theta_k in the denominator
         + ("per-vector residual max_i ||S x_i - theta_i x_i|| / |theta_i|" if eig == "bk32" else
            "E10 residual ||S x_i - theta_i x_i|| / theta_k, a different measure from the per-vector one of bk32")
         + f": max {ck[f'{eig}_max_res_rel']:.1e}"
         + (f", min {ck['bk32_min_res_rel']:.1e}, gate threshold of `eig_bk32` {ck['bk32_soglia_res']:g}; "
            f"fallback to the fp64 solves in {ck['bk32_ripieghi_fp64']}/{ck['bk32_chiamate']} calls (two passes, "
            f"both in the `operatori_gpu` time), TF32 guard (fp64 Krylov basis) in {ck['bk32_guardia_tf32']}/"
            f"{ck['bk32_chiamate']}; m x m eigh on the CPU on average {fmt(ck['bk32_eigh_cpu_s_medio'])} per mesh, counted "
            "in the `operatori_gpu` time" if eig == "bk32" else "") + ").",
         "", "### Per mesh, median [IQR]", "", "| variant | phase | dev. | original | down8k | up60k | all |",
         "|---|---|---|---|---|---|---|"]
    for m, phs in ((meth, ["caricamento", "operatori_gpu", "scrittura_operatori", "tabella_scala",
                           "lettura_operatori", "trasferimento", "forward", "totale_cpu", "totale_gpu", "totale"]),
                   ("nostro", ["totale_cpu", "totale_gpu", "totale"])):
        for ph in phs:
            if cell(m, ph) is None:
                continue
            cells = [f"{fmt(c['median'])} [{fmt(c['p25'])}, {fmt(c['p75'])}]" if (c := cell(m, ph, g)) is not None
                     else "-" for g in list(TOPOS) + ["tutti"]]
            lab = "GPU operators" if m == meth else "CPU operators (same job, reference)"
            L.append(f"| {lab} | {ph} | {cell(m, ph)['dev']} | " + " | ".join(cells) + " |")
    # means per mesh (the statistic of the extrapolation) next to the medians: CPU operators of the main measurement and
    # of the same job, GPU variant
    L += ["", "Mean per mesh (the statistic of the extrapolation; the tables above give the median): "
          + "; ".join(f"{lab} CPU {fmt(c)} + GPU {fmt(g)}" for lab, c, g in
                      (("GPU operators", ours["mc"], ours["mg"]),
                       ("CPU operators, same job", cell("nostro", "totale_cpu")["mean"], cell("nostro", "totale_gpu")["mean"]),
                       ("CPU operators, main measurement", means["nostro"]["mc"], means["nostro"]["mg"]))) + "."]
    L += ["", "### Per isolated pair (the two meshes from scratch + the pair)", "", "| method | CPU (core-s) | GPU (s) |",
          "|---|---|---|", f"| ours, GPU operators | {fmt(2 * ours['mc'] + cmp_pair)} | {fmt(2 * ours['mg'])} |"]
    for m, x in means.items():
        if m != "nostro":
            L.append(f"| {m} (main measurement) | {fmt(2 * x['mc'] + x['pc'])} | {fmt(2 * x['mg'] + x['pg'])} |")

    def wall(c, g):
        return c / CORES_REF + g

    rows, out = [], []
    for N in N_CMP:
        Pn = N * (N - 1) / 2
        cpu, gp = N * ours["mc"] + cmp_med[N], N * ours["mg"]
        rows.append((N, int(Pn), "ours, GPU operators", cpu, gp, wall(cpu, gp)))
        out.append({"N": N, "pairs": int(Pn), "method": meth, "cpu_core_s": cpu, "gpu_s": gp,
                    "wall_s_16core_1gpu": wall(cpu, gp), "ratio_vs_nostro": 1.0})
        for r in sc[sc.N == N].itertuples():
            out.append({"N": N, "pairs": int(Pn), "method": r.method, "cpu_core_s": r.cpu_core_s, "gpu_s": r.gpu_s,
                        "wall_s_16core_1gpu": r.wall_s_16core_1gpu,
                        "ratio_vs_nostro": r.wall_s_16core_1gpu / wall(cpu, gp)})
    pd.DataFrame(out).to_csv(gout / "scale.csv", index=False)
    L += ["", "### Scalability (linear EXTRAPOLATION, same model as the table above)", "",
          "| N | pairs | method | CPU (core-hours) | GPU (hours) | wall-clock, 16 cores + 1 GPU | x ours GPU |",
          "|---|---|---|---|---|---|---|"]
    for N, Pn, m, cpu, gp, w in rows:
        L.append(f"| {N:,} | {Pn:,} | {m} | {cpu / 3600:,.3g} | {gp / 3600:,.3g} | {fmt_h(w)} | 1.00 |")
        for r in sc[sc.N == N].itertuples():
            x = r.wall_s_16core_1gpu / w
            xs = f"{x:,.2f}" if x < 10 else f"{x:,.0f}"
            lab = "ours, CPU operators" if r.method == "nostro" else r.method
            L.append(f"| {N:,} | {Pn:,} | {lab} | {r.cpu_core_s / 3600:,.3g} | {r.gpu_s / 3600:,.3g} | "
                     f"{fmt_h(r.wall_s_16core_1gpu)} | {xs} |")
    # break-even with ICP: N m_o + P c_o = N m_i + P c_i  ->  N* = 1 + 2 (m_o - m_i) / (c_i - c_o)
    icp = means["icp"]
    L += ["", "### Break-even point against ICP + Chamfer mm", "",
          "N* = 1 + 2 (cost per mesh ours - ICP) / (cost per pair ICP - ours): from N* meshes upwards (all the "
          "pairs) ours costs less. Two cost models: wall-clock (core-s / 16 + GPU s, like the table) and "
          "summed resources (core-s + GPU s, a single core).", "", "summed resources (core-s + GPU s, a single core).",
          "|---|---|---|"]
    for lab, mc, mg in (("GPU operators", ours["mc"], ours["mg"]), ("CPU operators", means["nostro"]["mc"],
                                                                     means["nostro"]["mg"])):
        n_w = 1 + 2 * (wall(mc, mg) - wall(icp["mc"], icp["mg"])) / (wall(icp["pc"], icp["pg"]) - wall(cmp_pair, 0))
        n_r = 1 + 2 * ((mc + mg) - (icp["mc"] + icp["mg"])) / ((icp["pc"] + icp["pg"]) - cmp_pair)
        L.append(f"| {lab} | {n_w:,.1f} | {n_r:,.1f} |")
    L += ["", f"Checks of the step: `{json.dumps(ck)}`"]
    return L


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("sample", "geo", "det-render", "now", "detcheck", "ops", "ours", "cmp", "ulrssm",
                                     "report", "points"))
    p.add_argument("--ckpt", type=Path, default=None, help="points: EMA checkpoint of a _pure point arm")
    p.add_argument("--metric", choices=("icp", "nicp"), default="icp")
    p.add_argument("--work", type=Path, default=None, help="working folder of the job (renders, operators, cache)")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n-pairs", type=int, default=N_PAIRS)
    p.add_argument("--n-mesh", type=int, default=N_MESH)
    p.add_argument("--n-cmp", type=lambda s: tuple(int(x) for x in s.split(",")), default=N_CMP)
    p.add_argument("--pool", type=int, default=4, help="ulrssm: processes of round 0 (excluded)")
    p.add_argument("--ops-src", choices=tuple(OPS_SRC), default="cpu",
                   help="ours: CPU operators, E10 GPU (bk) or data-path GPU (bk32)")
    a = p.parse_args()
    if a.step not in ("sample", "report", "cmp", "geo") and a.work is None:
        p.error("--work is needed")
    {"sample": sample, "geo": geo, "det-render": det_render, "now": now, "detcheck": detcheck, "ops": ops, "ours": ours,
     "cmp": cmp, "ulrssm": ulrssm, "report": report, "points": points}[a.step](a)


if __name__ == "__main__":
    main()

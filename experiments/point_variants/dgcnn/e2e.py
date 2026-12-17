#!/usr/bin/env python3
"""MEASURED (wall-clock) end-to-end cost of FORMA-DGCNN Compact and FORMA-DN Compact with GPU operators on 10,000
SYNTHETIC meshes from the open generators (5,000 GNM Head from ``datasets/GNM_DISTILL``, 5,000 ICT from ``datasets/ICT_SCALE``; all
topology labels as they come in the shards; no real scan, no Ava or FaMoS data), same meshes,
same V100 + Xeon 8168 node (``PREREG_dgcnn_ava.md`` sec. 5). One process, one GPU, meshes in sequence.

    experiments/run.sh experiments/point_variants/dgcnn/e2e.py stage --work W                       (not timed: tar -> W/in)
    EXPERIMENTS_NV=--nv experiments/run.sh experiments/point_variants/dgcnn/e2e.py dgcnn --work W --out O
    EXPERIMENTS_NV=--nv VENV=.venv_e10 experiments/run.sh experiments/point_variants/dgcnn/e2e.py dn --work W --out O
    experiments/outlineB/run_o3d.sh experiments/point_variants/dgcnn/e2e.py icp --icp-set synth|hifi3d --work W --out O
    v3_work/unified_gt/run.sh experiments/point_variants/dgcnn/e2e.py report --out O        (e2e.sbatch: everything in one job)

Wall clock from the start of the step (imports and model loading included, ``avvio``) to the matrix of all
pairs on the host. Per mesh, in sequence:
  * **dgcnn** (checkpoint ``factorizeddgcnnpure`` s1234 e072, c from its own calibration): reading (``load_mesh``),
    global frame without operators (``global_v3.apply`` with the domain's u and R, as ``cc_pure.py``), transfer,
    ``surface_center``, ``sample_points`` (2,048 area-weighted points, CUDA generator with seed 0), ``embed_points``;
  * **dn** (FORMA-Compact s1234 of the paper, ``cc.CKPT``, c of the paper; GPU operators ``bk32`` of the data path as
    ``cc.py ours --ops-src bk32``): step 1 reading and area in mm^2 of all meshes and writing of the scale table
    (``build_scale_table``: area x u^2, domain); then per mesh ``gpu_ops.prepare`` (reading, center, area 1),
    ``compute_batch`` k 128 (fp64 solve on the up60k, eigh on the CPU, new cuDSS cache per mesh), operator npz on
    ``/tmp``, reading with the service loader (``eval_v3`` + ``GTReadyDatasetNPZ``), transfer and forward; the npz is
    deleted after the forward (10,000 npz with 128 eigenvectors do not fit in /tmp).
Comparison: calibrated d_F and d_P from ``fact_paired.distances`` (same formula, checked) for ALL N x N ordered
pairs on GPU in row blocks, copied into two float32 matrices on the host. Outputs in ``O``: ``<passo>.json`` (total
and per-phase times, checks), ``Z_<passo>.npz``, ``icp_<insieme>.json`` (measured rigid ICP, ``icp``); ``report``
writes ``results.md`` and ``e2e_measured.csv`` (``scala_ext.csv`` keeps only the projections).
"""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import tarfile
import time

T_START = time.perf_counter()
import numpy as np  # noqa: E402

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[2]
EXPERIMENTS = REPO / "experiments"
TRAINER = REPO / "v3_work/trainer"
EXT = EXPERIMENTS / "runs/evidence/cost_comparison_ext"
SOURCES = {"gnm": REPO / "datasets/GNM_DISTILL/shards", "ict": REPO / "datasets/ICT_SCALE/shards"}
N_PER = int(os.environ.get("DG_E2E_N", "5000"))                  # per generator; tests: small DG_E2E_N
DG_CKPT_CAL = EXPERIMENTS / "runs/evidence/backbone_ablation/compact/calib/factorizeddgcnnpurenative_s1234/calib.json"
ROW_BLOCK = 500


def env() -> dict:
    import torch
    return {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU",
            "torch": torch.__version__, "cpu": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                                                     if ln.startswith("model name")), "?"),
            "cores_job": len(os.sched_getaffinity(0)), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def items(work: Path) -> list:
    return json.loads((work / "items.json").read_text())


def stage(a) -> None:
    """The first N_PER meshes of each generator, from the shards in order, extracted into W/in (not timed)."""
    out = a.work / "in"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dom, d in SOURCES.items():
        n = 0
        for tf in sorted(d.glob("*.tar")):
            with tarfile.open(tf) as t:
                for m in t:
                    if not m.name.endswith(".npz") or "_GTready_" not in m.name:
                        continue
                    (out / m.name).write_bytes(t.extractfile(m).read())
                    rows.append({"name": m.name, "domain": dom, "label": m.name[:-4].split("_GTready_")[1]})
                    n += 1
                    if n == N_PER:
                        break
            if n == N_PER:
                break
        if n != N_PER:
            raise SystemExit(f"{dom}: {n} mesh")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("names repeated across generators")
    (a.work / "items.json").write_text(json.dumps(rows))
    print(f"[e2e] stage: {len(rows)} meshes in {out}", flush=True)


def frame(dom: str):
    import global_v3
    import build_scale_table as bst
    return float(json.loads(bst.FRAMES.read_text())["domains"][dom]["u"]), global_v3.rotations()[dom]


def dpu_of(ck: Path) -> float:
    import torch
    args = torch.load(ck, map_location="cpu", weights_only=False)["args"]       # as fact_paired.distances
    side = json.loads(Path(args["dist_npz"]).with_suffix(".json").read_text())
    return float(side.get("dp_per_unit", side.get("dP_per_unit"))) / float(args.get("gt_scale", 1.0))


def all_pairs(Z, c: float, dpu: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrated d_F and d_P of all N x N pairs (GPU in row blocks, host float32); seconds."""
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    Z = Z.double()
    S, U = torch.exp(Z[:, 0]), Z[:, 1:]
    N = len(Z)
    dF, dP = np.empty((N, N), np.float32), np.empty((N, N), np.float32)
    for i in range(0, N, ROW_BLOCK):
        p = torch.cdist(U[i:i + ROW_BLOCK], U) * dpu
        s = S[i:i + ROW_BLOCK, None]
        dF[i:i + ROW_BLOCK] = torch.sqrt((s - S[None]) ** 2 + s * S[None] * (c * p) ** 2).float().cpu().numpy()
        dP[i:i + ROW_BLOCK] = p.float().cpu().numpy()
    torch.cuda.synchronize()
    return dF, dP, time.perf_counter() - t0


def pairs_check(Z: np.ndarray, dF: np.ndarray, dP: np.ndarray, ck: Path, c: float) -> dict:
    """The matrices against ``fact_paired.distances`` on 20,000 random pairs (not timed)."""
    sys.path.insert(0, str(TRAINER / "tools"))
    import fact_paired as fp
    rng = np.random.default_rng(0)
    i, j = rng.integers(len(Z), size=20000), rng.integers(len(Z), size=20000)
    i, j = i[i != j], j[i != j]                       # diagonal: exact 0 against cdist rounding
    d = fp.distances(Z.astype(np.float64), i, j, ck, (c, c))
    rel = lambda x, y: float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-12)))  # noqa: E731
    return {"dF_cal_max_rel": rel(dF[i, j], d["form_cal"]), "dP_max_rel": rel(dP[i, j], d["shape"]),
            "dF_cal_max_abs": float(np.max(np.abs(dF[i, j] - d["form_cal"]))), "n": int(len(i))}


def finish(a, step: str, Z, ck: Path, c: float, phases: dict, t_avvio: float, extra: dict) -> None:
    dF, dP, t_pairs = all_pairs(Z, c, dpu_of(ck))
    wall = time.perf_counter() - T_START
    Zn = Z.double().cpu().numpy()
    rows = items(a.work)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f"Z_{step}.npz", Z=Zn, names=np.asarray([r["name"] for r in rows]))
    rep = {"passo": step, "n_mesh": len(rows), "coppie_ordered": len(rows) ** 2, "a_muro_s": wall,
           "avvio_s": t_avvio, "coppie_s": t_pairs, "fasi_s": {k: float(np.sum(v)) for k, v in phases.items()},
           "per_mesh_mediana_ms": {k: 1e3 * float(np.median(v)) for k, v in phases.items()},
           "checkpoint": str(ck.relative_to(REPO)), "c": c, "Z_non_finiti": int((~np.isfinite(Zn).all(1)).sum()),
           "controllo_coppie": pairs_check(Zn, dF, dP, ck, c), **extra, "env": env()}
    (a.out / f"{step}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"[e2e] {step}: {wall / 60:.2f} min wall-clock ({json.dumps(rep['fasi_s'])})", flush=True)


def dgcnn(a) -> None:
    import torch
    torch.set_num_threads(1)
    for p in (REPO / "v2_work/potential", TRAINER / "tools", TRAINER):
        sys.path.insert(0, str(p))
    import factorized_v3 as fz
    from model_v3 import build_model_v3
    from potential_operators import load_mesh
    cal = json.loads(DG_CKPT_CAL.read_text())
    ck = Path(cal["checkpoint"])
    pack = torch.load(ck, map_location="cpu", weights_only=False)
    cargs = argparse.Namespace(**pack["args"])
    assert cargs.backbone == "dgcnn_pure"
    dev = torch.device("cuda")
    m = build_model_v3(cargs, dev)
    m.load_state_dict(pack["state_dict"], strict=True)
    fz.set_output(m.eval(), "full")
    L0 = float(cargs.global_unit_mm)
    fr = {d: frame(d) for d in SOURCES}
    sync = torch.cuda.synchronize
    sync()
    t_avvio = time.perf_counter() - T_START
    ph = {k: [] for k in ("caricamento", "cornice", "trasferimento", "centratura", "campionamento", "forward")}
    Z = []
    with torch.no_grad():
        for r in items(a.work):
            t0 = time.perf_counter()
            V, F = load_mesh(a.work / "in" / r["name"])
            t1 = time.perf_counter()
            u, R = fr[r["domain"]]
            Vt = torch.as_tensor(V, dtype=torch.float32)
            X = global_v3_apply(Vt, u, R, L0)
            Ft = torch.as_tensor(np.asarray(F), dtype=torch.int64)
            t2 = time.perf_counter()
            Xd, Fd = X.to(dev), Ft.to(dev)
            sync()
            t3 = time.perf_counter()
            Xc = Xd - m.surface_center(Xd, Fd)
            sync()
            t4 = time.perf_counter()
            P = m.sample_points(Xc, Fd, None, None, centered=True)
            sync()
            t5 = time.perf_counter()
            Z.append(m.embed_points(P.unsqueeze(0), add_noise=False)[0])
            sync()
            t6 = time.perf_counter()
            for k, x in zip(ph, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                ph[k].append(x)
    finish(a, "dgcnn", torch.stack(Z), ck, float(cal["c_median"]), ph, t_avvio,
           {"ingresso": "vertices and faces; mass and evecs None (point_v3.sample_points, pure branch)"})


def global_v3_apply(Vt, u, R, L0):
    import global_v3
    return global_v3.apply(Vt, Vt.double().mean(0, keepdim=True), u, R, L0)


def dn(a) -> None:
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(EXPERIMENTS / "cost_comparison"))
    import cc
    for p in (REPO / "v2_work/potential", TRAINER / "tools", TRAINER, cc.E10, REPO / "v3_work/stream"):
        sys.path.insert(0, str(p))
    import build_scale_table as bst
    import gpu_eig
    import gpu_ops
    from potential_operators import load_mesh
    rows = items(a.work)
    ph = {k: [] for k in ("caricamento_area", "tabella_scala", "operatori_cpu_prep", "operatori_gpu",
                          "scrittura_operatori", "lettura_operatori", "trasferimento", "forward")}
    fr = {d: frame(d) for d in SOURCES}
    area = []
    for r in rows:                                                     # step 1: scale table (area in mm^2)
        t0 = time.perf_counter()
        V, F = load_mesh(a.work / "in" / r["name"])
        area.append(fr[r["domain"]][0] ** 2 * bst.total_area(V, F))
        ph["caricamento_area"].append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    table = a.work / "scale_table.npz"
    np.savez(table, names=np.asarray([r["name"] for r in rows]), domain=np.asarray([r["domain"] for r in rows]),
             area_mm2=np.asarray(area))
    ph["tabella_scala"].append(time.perf_counter() - t0)
    os.environ.update(FORMA_V3_FACTORIZED_OUT="full", FORMA_EVAL_SCENARIOS="clean", FORMA_V3_SCALE_TABLES=str(table))
    sys.path.insert(0, str(EXPERIMENTS / "ava256"))
    import eval_v3
    from conf_embed import ARGS
    _, cargs = eval_v3._ckpt_args(["--model_path", str(cc.CKPT)])
    import robustness.model_helpers  # noqa: F401
    import robustness.data_utils  # noqa: F401
    eval_v3.install(cargs)
    pert = REPO / "face_embedding/gt_encdec/remeshing/intrinsic/perturbated"
    sys.path[:0] = [str(pert), str(pert.parent)]
    import compare_model_vs_chamfer_topology_breakdown as bd
    base = bd.base
    ops = a.work / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    names = a.work / "names.npz"
    np.savez(names, names=np.asarray(["x"]), D_orig=np.zeros((1, 1)))
    sys.argv = ["e2e", "--model_path", str(cc.CKPT), "--data_dir", str(ops), "--dist_npz", str(names), *ARGS]
    cli = bd.parse_args()
    _, ckpt = base._resolve_run_dir_and_checkpoint(cli.model_path, selector=str(cli.checkpoint_selector))
    margs = base._resolve_runtime_args(cli, base.merge_run_args(ckpt, explicit_config_json=cli.config_json))
    base.seed_everything(int(margs.seed))
    dev = torch.device("cuda")
    model = base.build_model(args=margs, device=dev)
    model.load_state_dict(base.load_checkpoint_bundle(ckpt)["state_dict"], strict=True)
    model.eval()

    def bk32_once(geo, k, stats, cache, key, solve_dtype):          # as cc.ops_gpu (eig = bk32)
        return gpu_eig.eig_bk32(geo, k, solve_dtype=solve_dtype, cache=cache, key=key, stats=stats, cpu_eigh=True)

    gpu_ops.EIG["bk32"] = bk32_once
    sync = torch.cuda.synchronize
    sync()
    t_avvio = time.perf_counter() - T_START - sum(ph["caricamento_area"]) - ph["tabella_scala"][0]
    dataset, Z, res, rip = None, [], [], 0
    with torch.no_grad():
        for r in rows:
            sync()
            t0 = time.perf_counter()
            mm = gpu_ops.prepare(a.work / "in" / r["name"])
            t1 = time.perf_counter()
            st, cache = {}, {}
            opts = {"stats": st, "cache": cache, "key": "mesh",
                    "solve_dtype": torch.float64 if r["label"] == "up60k" else None}
            prec = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            try:
                o = gpu_ops.compute_batch([mm], 128, "bk32", dev, eig_opts=opts)[0]
            finally:
                torch.set_float32_matmul_precision(prec)
            gpu_eig.close_cache(cache)
            sync()
            t2 = time.perf_counter()
            gpu_ops.save_npz(o, ops / r["name"])
            t3 = time.perf_counter()
            if dataset is None:
                dataset = base.GTReadyDataset(margs.data_dir)
            dataset.files = [r["name"]]                 # service loader on the npz just written
            smp = dataset[0]
            t4 = time.perf_counter()
            sd = base.sample_to_device(smp, device=dev)
            sync()
            t5 = time.perf_counter()
            z, _ = base.forward_model(model=model, sample_dict=sd, V_in=sd["verts"], return_gate_info=False,
                                      add_noise=False)
            sync()
            t6 = time.perf_counter()
            (ops / r["name"]).unlink()
            Z.append(z.squeeze(0))
            res.append(float(st.get("max_res_rel", st.get("res_s", np.nan))))
            rip += "fallback_res" in st
            for k, x in zip(("operatori_cpu_prep", "operatori_gpu", "scrittura_operatori", "lettura_operatori",
                             "trasferimento", "forward"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                ph[k].append(x)
    finish(a, "dn", torch.stack(Z), ckpt, c_paper(cc), ph, t_avvio,
           {"bk32_max_res_rel": float(np.nanmax(res)), "bk32_ripieghi_fp64": rip, "args": list(ARGS)})


_G: dict = {}


def _icp_pair(t):
    """One pair as ``cc.geo`` (metric icp): 4,096 points with the matrix seeds, ``blmm.icp`` in mm, Chamfer p2p."""
    i, j, seed = t
    blmm, fb, rfr, C = _G["blmm"], _G["fb"], _G["rfr"], _G["C"]
    t0 = time.perf_counter()
    Xs = rfr.sample_pts(C[i], blmm.N_POINTS, seed)
    Ys = rfr.sample_pts(C[j], blmm.N_POINTS, seed + 1)
    X_rig = blmm.icp(Xs, Ys, "mm")
    d = float(np.mean(fb.p2p_distance(X_rig, Ys, fb.chamfer_correspondence(X_rig, Ys))))
    return d * _G["unit"], time.perf_counter() - t0


def physical_cpus() -> list:
    """One logical CPU per PHYSICAL core among those of the job (package, core_id from /sys); no hyperthreading sibling."""
    seen, out = set(), []
    for c in sorted(os.sched_getaffinity(0)):
        t = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        key = (t / "physical_package_id").read_text().strip(), (t / "core_id").read_text().strip()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _pin(q) -> None:
    os.sched_setaffinity(0, {q.get()})


def proj_ext(N: int) -> float:
    """Projection of ``scala_ext`` for icp_anchor at any N: cost per mesh m and per pair p from the rows N = 100 and
    1,000 (cpu_core_s = N m + N(N-1)/2 p), wall-clock = cpu_core_s / CORES_REF as in ``cc_ext.report``."""
    import pandas as pd
    e = pd.read_csv(EXT / "scala_ext.csv")
    e = e[e.method == "icp_anchor"].set_index("N")
    A = np.array([[n, n * (n - 1) / 2] for n in (100, 1000)])
    m, q = np.linalg.solve(A, e.loc[[100, 1000], "cpu_core_s"].to_numpy())
    return float((N * m + N * (N - 1) / 2 * q) / 16)


def icp(a) -> None:
    """Rigid ICP + Chamfer in mm (``cc.py geo``, ``blmm``) on ALL pairs of N meshes, N in ``--icp-n``, 16 processes
    each pinned to a different PHYSICAL core (``physical_cpus``; fewer than 16 physical cores = error), as the projection
    of ``scala_ext`` (``CORES_REF``). ``--icp-set synth``: the first N/2 GNM and N/2 ICT meshes of W/in, coordinates as
    ``blmm.work_coords`` in ``mm`` (``to_mm`` with the domain's E12 frame, center, / L of the cc view); ``hifi3d``: the
    first N meshes of the ``cost_comparison_ext`` sample (``parts/sample.json``, read-only), the real
    ``blmm.work_coords``. Per pair ``_icp_pair``. Wall-clock time of meshes + pairs per N (open3d / facebench imports excluded)."""
    import multiprocessing as mp
    sys.path.insert(0, str(EXPERIMENTS / "cost_comparison"))
    import cc
    import blmm
    import facebench as fb
    import run_facebench_remesh as rfr
    cpus = physical_cpus()
    if len(cpus) < cc.CORES_REF:
        raise SystemExit(f"icp: {len(cpus)} physical cores in the job, {cc.CORES_REF} needed (--hint=nomultithread)")
    cpus = cpus[:cc.CORES_REF]
    prm = blmm.params()
    L = float(prm["domains"][blmm.VIEWS[cc.VIEW]["domain"]]["L"])    # working unit of the cc view (mm)
    Ns = [int(x) for x in a.icp_n.split(",")]
    if a.icp_set == "synth":
        rows = items(a.work)
        sel = [a.work / "in" / r["name"] for r in rows if r["domain"] == "gnm"][:max(Ns) // 2] + \
            [a.work / "in" / r["name"] for r in rows if r["domain"] == "ict"][:max(Ns) // 2]
        dom = {pth: r["domain"] for pth, r in zip([a.work / "in" / r["name"] for r in rows], rows)}
        fr = json.loads(blmm.FRAMES_JSON.read_text())["domains"]

        def coords(pth):
            V, _ = blmm.load_raw(pth)
            f = fr[dom[pth]]
            Vmm = f["u"] * V @ np.asarray(f["R"]).T + np.asarray(f["t"])
            return (Vmm - Vmm.mean(0)) / L
    else:
        S = cc.load_sample(EXT)
        sel = [S["path"][k] for k in sorted(S["path"])][:max(Ns)]

        def coords(pth):
            return blmm.work_coords(cc.VIEW, "mm", pth, prm)[0]
    t_avvio = time.perf_counter() - T_START
    res = []
    for N in Ns:
        part = sel[:N // 2] + sel[max(Ns) // 2:max(Ns) // 2 + N // 2] if a.icp_set == "synth" else sel[:N]
        t0 = time.perf_counter()
        C = [coords(pth) for pth in part]
        t_mesh = time.perf_counter() - t0
        _G.update(blmm=blmm, fb=fb, rfr=rfr, C=C, unit=L)
        iu, ju = np.triu_indices(len(C), 1)
        tasks = [(int(i), int(j), q) for q, (i, j) in enumerate(zip(iu, ju))]
        q = mp.get_context("fork").Queue()
        for c in cpus:
            q.put(c)
        t1 = time.perf_counter()
        with mp.get_context("fork").Pool(cc.CORES_REF, initializer=_pin, initargs=(q,)) as pool:
            out = pool.map(_icp_pair, tasks, chunksize=4)
        t_pairs = time.perf_counter() - t1
        d, tp = np.asarray([x[0] for x in out]), np.asarray([x[1] for x in out])
        wall, pr = t_mesh + t_pairs, proj_ext(N)
        res.append({"N": N, "coppie": len(tasks), "a_muro_s": wall, "mesh_s": t_mesh, "coppie_a_muro_s": t_pairs,
                    "coppie_core_s": float(tp.sum()), "per_coppia_media_ms": 1e3 * float(tp.mean()),
                    "per_coppia_mediana_ms": 1e3 * float(np.median(tp)), "proiezione_scala_ext_s": pr,
                    "scarto_pct": 100 * (wall / pr - 1), "distanze_mm_mediana": float(np.median(d)),
                    "distanze_non_finite": int((~np.isfinite(d)).sum())})
        print(f"[e2e] icp {a.icp_set} N={N}: {wall:.1f} s wall-clock, projection {pr:.1f} s ({res[-1]['scarto_pct']:+.1f}%), "
              f"per pair {res[-1]['per_coppia_media_ms']:.1f} ms", flush=True)
    rep = {"passo": "icp", "insieme": a.icp_set, "processi": cc.CORES_REF, "cpu_fissate": cpus, "avvio_s": t_avvio,
           "unit_mm": L, "per_N": res, "mesh": [str(x) for x in sel], "env": env()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"icp_{a.icp_set}.json").write_text(json.dumps(rep, indent=1) + "\n")


def c_paper(cc) -> float:
    import csv
    return float(next(x for x in csv.DictReader(open(cc.CALIB)) if x["key"] == "factorized_s1234")["c_median"])


def report(a) -> None:
    """``results.md`` and ``e2e_measured.csv`` (wall-clock measurements of this protocol, kept apart from ``scala_ext.csv``: only
    the projections stay there). Ratios only between measurements; the factors against ICP at 10^4 use the projection of
    ``scala_ext`` validated by the ``icp`` measurements and are declared as such."""
    import pandas as pd
    R = {s: json.loads((a.out / f"{s}.json").read_text()) for s in ("dgcnn", "dn")}
    I = {k: json.loads((a.out / f"icp_{k}.json").read_text()) for k in ("synth", "hifi3d") if (a.out / f"icp_{k}.json").exists()}
    N = R["dgcnn"]["n_mesh"]
    w = {s: R[s]["a_muro_s"] for s in R}
    rows = [{"metodo": k, "insieme": "synthetic GNM/ICT", "N": N, "coppie": N * (N - 1) // 2, "a_muro_s": w[s],
             "protocol": "1 process, 1 V100, meshes in sequence, serial CPU phases; startup included",
             "job": R[s]["env"]["job"], "host": R[s]["env"]["host"]} for s, k in (("dgcnn", "forma_dgcnn"), ("dn", "forma_dn_gpu_bk32"))]
    for k, x in I.items():
        rows += [{"metodo": "icp_rigid_chamfer", "insieme": {"synth": "synthetic GNM/ICT", "hifi3d": "HIFI3D (cost_comparison sample)"}[k],
                  "N": r["N"], "coppie": r["coppie"], "a_muro_s": r["a_muro_s"],
                  "protocol": f"{x['processi']} processes on distinct physical cores, meshes + pairs (imports excluded)",
                  "job": x["env"]["job"], "host": x["env"]["host"], "proiezione_scala_ext_s": r["proiezione_scala_ext_s"],
                  "scarto_pct": r["scarto_pct"]} for r in x["per_N"]]
    pd.DataFrame(rows).to_csv(a.out / "e2e_measured.csv", index=False)
    icp10 = proj_ext(N)
    L = ["# MEASURED end-to-end cost: FORMA-DGCNN Compact, FORMA-DN Compact (GPU operators) and rigid ICP",
         "", "Generated by `experiments/point_variants/dgcnn/e2e.py report` (definitions in the docstring); numbers in `e2e_measured.csv`. "
         "Wall-clock measurements; `scala_ext.csv` contains only projections and is not touched from here.", "",
         f"## FORMA on {N:,} synthetic meshes (same job, one after the other, same allocation)", "",
         "One process, one V100, meshes in sequence, serial CPU phases for both (same protocol); wall-clock time "
         "from the start of the step (imports and model included) to the matrix of all pairs on the host.", "",
         "| method | wall-clock (min) | startup s | per mesh, sum of phases (min) | all N x N pairs (s) | non-finite Z |",
         "|---|---|---|---|---|---|"]
    for s, lab in (("dgcnn", "FORMA-DGCNN Compact s1234"), ("dn", "FORMA-DN Compact s1234, GPU operators bk32")):
        L.append(f"| {lab} | {w[s] / 60:.2f} | {R[s]['avvio_s']:.1f} | {sum(R[s]['fasi_s'].values()) / 60:.2f} | "
                 f"{R[s]['coppie_s']:.1f} | {R[s]['Z_non_finiti']} |")
    L += ["", f"Measured ratio DN / DGCNN: **{w['dn'] / w['dgcnn']:.1f}x**.", "",
          "## Measured rigid ICP + Chamfer against the projection of `scala_ext` (`icp_anchor`)", "",
          "All pairs of N meshes, 16 processes pinned to 16 distinct physical cores (no hyperthreading sibling); "
          "wall-clock = meshes + pairs. Projection at any N from the `scala_ext` formula (cost per mesh and per pair from the "
          "rows N = 100 and 1,000, / 16).", "",
          "| set | N | pairs | measured s | projection s | deviation | per pair, mean ms |", "|---|---|---|---|---|---|---|"]
    for k, x in I.items():
        for r in x["per_N"]:
            L.append(f"| {k} | {r['N']} | {r['coppie']:,} | {r['a_muro_s']:.1f} | {r['proiezione_scala_ext_s']:.1f} | "
                     f"{r['scarto_pct']:+.1f}% | {r['per_coppia_media_ms']:.1f} |")
    L += ["", f"ICP at N = {N:,} with the projection of `scala_ext`: {icp10 / 86400:.2f} days = {icp10 / 60:,.0f} min "
          f"(PROJECTION, validated by the rows above). Factors ICP projection / FORMA measurement: DGCNN "
          f"{icp10 / w['dgcnn']:,.0f}x, DN {icp10 / w['dn']:,.0f}x.", "",
          "## Phases (sum over 10,000 meshes, s; median per mesh, ms)", ""]
    for s in R:
        L.append(f"- `{s}`: " + "; ".join(f"{k} {v:.1f} s ({R[s]['per_mesh_mediana_ms'][k]:.2f} ms)"
                                          for k, v in R[s]["fasi_s"].items()))
    L += ["", "## Checks and environment", ""] + \
        [f"- `{s}`: `{json.dumps({k: v for k, v in R[s].items() if k not in ('fasi_s', 'per_mesh_mediana_ms')})}`" for s in R] + \
        [f"- `icp {k}`: `{json.dumps({q: v for q, v in x.items() if q not in ('per_N', 'mesh')})}`" for k, x in I.items()]
    (a.out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("stage", "dgcnn", "dn", "icp", "report"))
    p.add_argument("--work", type=Path, default=None)
    p.add_argument("--out", type=Path, default=EXT / "e2e_synth")
    p.add_argument("--icp-set", choices=("synth", "hifi3d"), default="synth")
    p.add_argument("--icp-n", default="50,100,150")
    a = p.parse_args()
    {"stage": stage, "dgcnn": dgcnn, "dn": dn, "icp": icp, "report": report}[a.step](a)


if __name__ == "__main__":
    main()

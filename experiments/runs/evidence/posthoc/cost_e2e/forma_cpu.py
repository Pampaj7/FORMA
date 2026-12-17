#!/usr/bin/env python3
"""MEASURED end-to-end cost of FORMA on CPU ONLY (POST HOC): FORMA-DN Compact with the DiffusionNet operators on CPU
(``areanorm_operators.compute_operators``: scipy Laplacian, eigsh k 128 and gradients, the lines of ``cc.py ops``) and
FORMA-DGCNN Compact, on the same 10,000 synthetic meshes as the GPU measurement (job <job>, ``e2e.py``) and with the
protocol of the fits (``fit_e2e.py``, job <job>): 16 processes pinned to 16 distinct PHYSICAL cores (``e2e.physical_cpus``
/ ``e2e._pin``), one thread each, no GPU allocated. Designed for the same node type (V100 + Xeon 8168); the
measurement of 30/10 is on AMD EPYC 7302 (<host>, <host>/03 full): exact commands in an internal note (not included).

    CUDA_VISIBLE_DEVICES= experiments/run.sh -u experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py dgcnn|dn|seeds --work W [--out DIR]
    (forma_cpu.sbatch: staging with ``e2e.stage``, then dgcnn and dn one after the other in the same allocation;
    ``seeds``: only the dgcnn seed check, FC_STEPS=seeds DG_E2E_N=500)

Per mesh, in the 16 processes (imported functions, none modified; phases as in ``e2e.py``):
  * dgcnn: ``caricamento`` (load_mesh), ``cornice`` (global_v3.apply), ``centratura``, ``campionamento`` (2,048 points,
    CPU generator with seed 0: points DIFFERENT from those of the CUDA generator of e2e.py), ``forward``;
  * dn: step 1 ``caricamento_area`` (area in mm^2 for the scale table, in the pool), ``tabella_scala`` (main
    process); then ``operatori_cpu_prep`` (read, centre, area 1), ``operatori_cpu`` (compute_operators k 128),
    ``scrittura_operatori`` and ``lettura_operatori`` (npz on /tmp and the service loader, as in ``e2e.dn``),
    ``trasferimento`` (sample_to_device on the CPU), ``forward``.
One-off (``avvio``): imports, model, ``eval_v3`` hooks. Pairs: ``e2e.all_pairs`` (calibrated d_F and d_P of
all N x N pairs in row blocks, torch) in the main process with ONE thread, as for the pairs of the fits.
Checks (outside the timing): ``e2e.pairs_check``; CPU embeddings against those of the GPU measurement
(``cost_comparison_ext/e2e_synth/Z_<step>.npz``, by name): max |dZ| and deviation of the d_P on random pairs; dgcnn:
the same between two seeds of the CPU generator (0 and 1) on the first ``N_SEED`` meshes of EACH domain, the baseline
sampling noise (``seeds_check``; also standalone with the ``seeds`` step, output ``<out>/seeds_dgcnn.json``).
Output ``<out>/cpu_<step>.json`` (aggregates only).
"""
from __future__ import annotations

import time

T_START = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO / "experiments/point_variants/dgcnn"))
import e2e  # noqa: E402  (read only: items, frame, global_v3_apply, all_pairs, pairs_check, physical_cpus, _pin)
from fit_e2e import stats  # noqa: E402

N_PROJ, CORES, SEED, N_SEED = 10_000, 16, 1234, 500
PHASES = {"dgcnn": ("caricamento", "cornice", "centratura", "campionamento", "forward"),
          "dn": ("operatori_cpu_prep", "operatori_cpu", "scrittura_operatori", "lettura_operatori", "trasferimento",
                 "forward")}
_G: dict = {}


def pool_map(fn, rows: list, cpus: list) -> tuple[list, float]:
    """``fn`` on each row in 16 processes pinned to distinct physical cores; wall seconds."""
    q = mp.get_context("fork").Queue()
    for c in cpus:
        q.put(c)
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(CORES, initializer=e2e._pin, initargs=(q,)) as pool:
        out = pool.map(fn, rows, chunksize=1)
    return out, time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------ dgcnn

def setup_dgcnn() -> tuple[Path, float]:
    """As in ``e2e.dgcnn`` up to the loop, on the cpu device."""
    import torch
    for p in (REPO / "v2_work/potential", e2e.TRAINER / "tools", e2e.TRAINER):
        sys.path.insert(0, str(p))
    import factorized_v3 as fz
    from model_v3 import build_model_v3
    cal = json.loads(e2e.DG_CKPT_CAL.read_text())
    ck = Path(cal["checkpoint"])
    pack = torch.load(ck, map_location="cpu", weights_only=False)
    cargs = argparse.Namespace(**pack["args"])
    assert cargs.backbone == "dgcnn_pure"
    m = build_model_v3(cargs, torch.device("cpu"))
    m.load_state_dict(pack["state_dict"], strict=True)
    fz.set_output(m.eval(), "full")
    _G.update(model=m, L0=float(cargs.global_unit_mm), fr={d: e2e.frame(d) for d in e2e.SOURCES})
    return ck, float(cal["c_median"])


def _dg(r: dict):
    import torch
    from potential_operators import load_mesh
    m = _G["model"]
    with torch.no_grad():
        t = [time.perf_counter()]
        V, F = load_mesh(_G["work"] / "in" / r["name"])
        t.append(time.perf_counter())
        u, R = _G["fr"][r["domain"]]
        Vt = torch.as_tensor(V, dtype=torch.float32)
        X = e2e.global_v3_apply(Vt, u, R, _G["L0"])
        Ft = torch.as_tensor(np.asarray(F), dtype=torch.int64)
        t.append(time.perf_counter())
        Xc = X - m.surface_center(X, Ft)
        t.append(time.perf_counter())
        P = m.sample_points(Xc, Ft, None, None, centered=True)
        t.append(time.perf_counter())
        z = m.embed_points(P.unsqueeze(0), add_noise=False)[0]
        t.append(time.perf_counter())
    return dict(zip(PHASES["dgcnn"], np.diff(t).tolist())), z.double().numpy()


# --------------------------------------------------------------------------------------------------- dn

def _area(r: dict) -> tuple[float, float]:
    """Step 1 of ``e2e.dn``: (area in mm^2, seconds)."""
    import build_scale_table as bst
    from potential_operators import load_mesh
    t0 = time.perf_counter()
    V, F = load_mesh(_G["work"] / "in" / r["name"])
    a = _G["fr"][r["domain"]][0] ** 2 * bst.total_area(V, F)
    return a, time.perf_counter() - t0


def setup_dn(work: Path, table: Path) -> tuple[Path, float]:
    """As in ``e2e.dn`` (lines 235-259) on the cpu device, without the bk32 eigenvectors (the operators are the CPU ones)."""
    import torch
    sys.path.insert(0, str(e2e.EXPERIMENTS / "cost_comparison"))
    import cc
    os.environ.update(FORMA_V3_FACTORIZED_OUT="full", FORMA_EVAL_SCENARIOS="clean", FORMA_V3_SCALE_TABLES=str(table))
    sys.path.insert(0, str(e2e.EXPERIMENTS / "ava256"))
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
    ops = work / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    names = work / "names.npz"
    np.savez(names, names=np.asarray(["x"]), D_orig=np.zeros((1, 1)))
    sys.argv = ["forma_cpu", "--model_path", str(cc.CKPT), "--data_dir", str(ops), "--dist_npz", str(names), *ARGS]
    cli = bd.parse_args()
    _, ckpt = base._resolve_run_dir_and_checkpoint(cli.model_path, selector=str(cli.checkpoint_selector))
    margs = base._resolve_runtime_args(cli, base.merge_run_args(ckpt, explicit_config_json=cli.config_json))
    base.seed_everything(int(margs.seed))
    model = base.build_model(args=margs, device=torch.device("cpu"))
    model.load_state_dict(base.load_checkpoint_bundle(ckpt)["state_dict"], strict=True)
    model.eval()
    _G.update(base=base, margs=margs, model=model, ops=ops)
    return ckpt, e2e.c_paper(cc)


def _dn(r: dict):
    import torch
    import areanorm_operators as ao
    base, cpu = _G["base"], torch.device("cpu")
    t = [time.perf_counter()]
    V, F = ao.load_mesh(_G["work"] / "in" / r["name"])
    Vn = (V - V.mean(0)) / np.sqrt(ao.total_area(V, F))                # lines of areanorm_operators.main (cc.ops)
    t.append(time.perf_counter())
    _, mass, L, evals, evecs, gX, gY = ao.compute_operators(torch.tensor(Vn, dtype=torch.float32),
                                                            torch.tensor(F, dtype=torch.int32), k_eig=128)
    t.append(time.perf_counter())
    ao.save_npz(_G["ops"] / r["name"], Vn, F, mass, L, evals, evecs, gX, gY)
    t.append(time.perf_counter())
    if "dataset" not in _G:
        _G["dataset"] = base.GTReadyDataset(_G["margs"].data_dir)
    _G["dataset"].files = [r["name"]]                                   # service loader on the npz just written
    smp = _G["dataset"][0]
    t.append(time.perf_counter())
    sd = base.sample_to_device(smp, device=cpu)
    t.append(time.perf_counter())
    with torch.no_grad():
        z, _ = base.forward_model(model=_G["model"], sample_dict=sd, V_in=sd["verts"], return_gate_info=False,
                                  add_noise=False)
    t.append(time.perf_counter())
    (_G["ops"] / r["name"]).unlink()
    return dict(zip(PHASES["dn"], np.diff(t).tolist())), z.squeeze(0).double().numpy()


# ------------------------------------------------------------------------------------------------- main

def gpu_Z(step: str, rows: list) -> np.ndarray:
    """Embeddings of the GPU measurement (job <job>) in the order of ``rows`` (by name)."""
    with np.load(e2e.EXT / "e2e_synth" / f"Z_{step}.npz") as z:
        pos = {str(n): i for i, n in enumerate(z["names"])}
        return z["Z"][[pos[r["name"]] for r in rows]]


def zdiff(Zc: np.ndarray, Zr: np.ndarray) -> dict:
    """|Zc - Zr| and deviation of the d_P (norm over u, up to dp_per_unit) on 20,000 random pairs; Zr = reference."""
    d = np.abs(Zc - Zr)
    rng = np.random.default_rng(SEED)
    i, j = rng.integers(len(Zc), size=(2, 20000))
    i, j = i[i != j], j[i != j]
    du = lambda X: np.linalg.norm(X[i, 1:] - X[j, 1:], axis=1)  # noqa: E731
    pc, pr = du(Zc), du(Zr)
    return {"mesh": len(Zc), "Z_max_abs": float(d.max()), "Z_mediana_abs": float(np.median(d)),
            "log_s_max_abs": float(d[:, 0].max()), "u_max_abs": float(d[:, 1:].max()),
            "dP_unita_u_max_abs": float(np.abs(pc - pr).max()), "dP_unita_u_max_rel": float(np.max(np.abs(pc - pr) / pr)),
            "dP_unita_u_mediana_rif": float(np.median(pr)), "coppie_dP": int(len(i))}


def _dg_seed(r: dict) -> np.ndarray:
    """Sampling-noise check (not timed): the same embedding with the CPU generator at seed 1."""
    import point_v3
    point_v3.EVAL_SEED = 1
    return _dg(r)[1]


def seeds_check(rows: list, cpus: list) -> dict:
    """The first ``N_SEED`` meshes of EACH domain (the GNM shards come first, ``e2e.stage``): per domain CPU seed 1
    against CPU seed 0 (sampling noise) and CPU seed 0 against the GPU (job <job>). Not timed."""
    sel = [r for d in e2e.SOURCES for r in [x for x in rows if x["domain"] == d][:N_SEED]]
    Z0 = np.stack([x[1] for x in pool_map(_dg, sel, cpus)[0]])
    Z1 = np.stack(pool_map(_dg_seed, sel, cpus)[0])
    Zg, dom = gpu_Z("dgcnn", sel), np.array([r["domain"] for r in sel])
    return {d: {"cpu_seme1_vs_cpu_seme0": zdiff(Z1[dom == d], Z0[dom == d]),
                "cpu_seme0_vs_gpu": zdiff(Z0[dom == d], Zg[dom == d])} for d in e2e.SOURCES}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("dgcnn", "dn", "seeds"))
    ap.add_argument("--work", type=Path, required=True, help="e2e.stage folder (in/, items.json)")
    ap.add_argument("--out", type=Path, default=HERE / "cpu")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise SystemExit("forma_cpu: the GPU is visible; a job without GPU is required (--gres=NONE, CUDA_VISIBLE_DEVICES=)")
    torch.cuda.synchronize = lambda *x: None                            # e2e.all_pairs on the CPU: nothing to synchronize
    cpus = e2e.physical_cpus()
    if len(cpus) < CORES:
        raise SystemExit(f"{len(cpus)} physical cores in the job, {CORES} needed (--hint=nomultithread)")
    cpus = cpus[:CORES]
    rows = e2e.items(a.work)
    _G["work"] = a.work
    meta = {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "passo": a.step,
            "cuda_disponibile": torch.cuda.is_available(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "SLURM_JOB_GPUS": os.environ.get("SLURM_JOB_GPUS"), "torch_thread": torch.get_num_threads(),
            "cpu_fissate": cpus, "loadavg_inizio": os.getloadavg(), "inizio": time.strftime("%F %T"), "env": e2e.env()}
    if a.step == "seeds":                                                # only the check, no timing
        setup_dgcnn()
        out = {"meta": meta, "n_per_dominio": N_SEED, "seeds_per_dominio": seeds_check(rows, cpus)}
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "seeds_dgcnn.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        print(f"[forma-cpu] seeds: {json.dumps(out['seeds_per_dominio'])}", flush=True)
        return
    seg = {}
    if a.step == "dgcnn":
        ck, c = setup_dgcnn()
        seg["avvio_s"] = time.perf_counter() - T_START
        res, seg["mesh_a_muro_s"] = pool_map(_dg, rows, cpus)
        ph = {k: [r[0][k] for r in res] for k in PHASES["dgcnn"]}
    else:
        for p in (REPO / "v2_work/potential", e2e.TRAINER / "tools", e2e.TRAINER):
            sys.path.insert(0, str(p))
        _G["fr"] = {d: e2e.frame(d) for d in e2e.SOURCES}
        t_avvio1 = time.perf_counter() - T_START
        area, seg["passo1_a_muro_s"] = pool_map(_area, rows, cpus)
        t0 = time.perf_counter()
        table = a.work / "scale_table.npz"
        np.savez(table, names=np.asarray([r["name"] for r in rows]), domain=np.asarray([r["domain"] for r in rows]),
                 area_mm2=np.asarray([x[0] for x in area]))
        t1 = time.perf_counter()
        seg["tabella_scala_s"] = t1 - t0
        ck, c = setup_dn(a.work, table)
        seg["avvio_s"] = t_avvio1 + time.perf_counter() - t1
        res, seg["mesh_a_muro_s"] = pool_map(_dn, rows, cpus)
        ph = {"caricamento_area": [x[1] for x in area], **{k: [r[0][k] for r in res] for k in PHASES["dn"]}}
    Z = torch.as_tensor(np.stack([r[1] for r in res]))
    dF, dP, t_pairs = e2e.all_pairs(Z, c, e2e.dpu_of(ck))
    wall = time.perf_counter() - T_START
    meta.update(loadavg_fine_misura=os.getloadavg(), fine_misura=time.strftime("%F %T"))
    Zn, Zg = Z.numpy(), gpu_Z(a.step, rows)
    core = np.sum([v for v in ph.values()], axis=0)                     # core-s per mesh (sum of the phases)
    if len(rows) < N_PROJ:                                              # trial: pairs at 10^4 on repeated rows
        t2 = time.perf_counter()
        e2e.all_pairs(Z[np.resize(np.arange(len(rows)), N_PROJ)], c, e2e.dpu_of(ck))
        p10, p10_how = time.perf_counter() - t2, f"MEASURED in blocks on {N_PROJ} rows (the {len(rows)} repeated)"
    else:
        p10, p10_how = t_pairs, "MEASURED (N = 10,000)"
    fixed = wall - seg["mesh_a_muro_s"] - seg.get("passo1_a_muro_s", 0.0) - t_pairs
    out = {"meta": meta, "n_mesh": len(rows), "coppie_ordered": len(rows) ** 2, "a_muro_s": wall, **seg,
           "coppie_s": t_pairs, "coppie_thread": torch.get_num_threads(), "core_s_mesh": float(core.sum()),
           "core_h": float((core.sum() + seg["avvio_s"] + seg.get("tabella_scala_s", 0.0) + t_pairs) / 3600),
           "per_mesh_s": stats(core), "fasi_s": {k: stats(v) for k, v in ph.items()},
           "proiezione_N1e4": {"a_muro_s": fixed + N_PROJ * core.mean() / CORES + p10, "coppie_s": p10,
                               "coppie_come": p10_how, "mesh_s": N_PROJ * core.mean() / CORES,
                               "formula": "measured fixed parts + 10^4 x mean core-s per mesh / 16 + pairs at 10^4"},
           "checkpoint": str(ck.relative_to(REPO)), "c": c, "Z_non_finiti": int((~np.isfinite(Zn).all(1)).sum()),
           "controlli": {"coppie": e2e.pairs_check(Zn, dF, dP, ck, c), "cpu_vs_gpu": zdiff(Zn, Zg),
                         "Z_gpu": f"cost_comparison_ext/e2e_synth/Z_{a.step}.npz (job <job>)"}}
    if a.step == "dgcnn":                                               # CPU and CUDA points differ: baseline noise
        out["controlli"]["seeds_per_dominio"] = seeds_check(rows, cpus)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"cpu_{a.step}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(f"[forma-cpu] {a.step}: {len(rows)} meshes; wall {wall:.1f} s ({json.dumps(seg)}, pairs {t_pairs:.2f}); "
          f"per mesh mean {core.mean():.3f} core-s; projection 10^4 {out['proiezione_N1e4']['a_muro_s'] / 60:.1f} min; "
          f"checks {json.dumps(out['controlli'])}", flush=True)


if __name__ == "__main__":
    main()

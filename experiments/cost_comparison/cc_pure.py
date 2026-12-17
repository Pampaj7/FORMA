#!/usr/bin/env python3
"""Cost per comparison, pure PointNet arm (Compact recipe, part A of the backbone ablation,
``experiments/backbone_ablation/RESULTS_partA_20261027.md``, checkpoint ``factorizedpointnetpure`` s1234 e072) on the SAME type
of node as ``cost_comparison_ext`` (Xeon 8168 + V100) and with the SAME protocol (``parts/sample.json``, 1 warm-up
round excluded + ``--reps``, one CPU thread per process, ``cc.rec``). The anchor ``nostro_gpu`` (``cc.py ops``,
``ours``, ``ours --ops-src bk32``) is remeasured in the same job.

    EXPERIMENTS_NV=--nv experiments/run.sh experiments/cost_comparison/cc_pure.py embed --work W --out O      (GPU)
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc_pure.py cmp --out O
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc_pure.py report --out O
    (cc_pure.sbatch: all steps in one job)

**No operators.** ``pointnet_pure`` (``point_v3.PointEncoderV3``, ``pure`` branch) reads only vertices and faces: mass and
evecs not read (here passed as None), centre = true area barycentre, 2048 points with probability proportional
to the true area, fixed-seed generator in eval. No eigenvectors, Laplacian, gradients nor scale table.

**embed** (per-mesh phases): ``caricamento`` (``areanorm_operators.load_mesh``), ``cornice`` (global frame without
operators like ``cc.py points``: X = (V - mean of the vertices) u R_d^T / L0; the centre does not matter, the model recentres),
on GPU ``trasferimento``, ``centratura`` (``surface_center``), ``campionamento`` (``sample_points`` with
``centered=True``: the two lines of ``sample_points`` split) and ``forward`` (``embed_points``). Then, NOT timed,
the same input on CPU with the rebuilt CUDA sampling (``backbone_ablation/cpu/cuda_sampling.py``, the one of the
part A embeddings) to separate frame and sampling in the checks. Embeddings in ``<out>/Z_pointnet_pure.npz``.
**cmp**: ``fact_paired.distances`` on all the pairs of N meshes like ``cc.py cmp`` (blocks of ``cc.CMP_CHUNK``), with the
checkpoint of the arm and with factorized s1234 alternated in the same round (same function and dimension 257), vectors
drawn with replacement from the embeddings of part A and of the acceptance test.
``--arm dgcnn_pure`` (FORMA-DGCNN Compact, ``factorizeddgcnnpure`` s1234 e072, ``point_variants/PREREG_dgcnn_ava.md``
sect. 3.7): same steps; reference = the development embeddings of the arm (``cpu_embed.py``, ``native``
sampling), so the CPU check uses the native sampling (no CUDA rebuilding); outputs in
``cost_comparison_ext/dgcnn_pure`` and rows ``forma_dgcnn`` in ``cost_comparison_ext/scala_ext.csv`` (report).
**report**: ``tempi.csv``, ``sintesi.csv``, ``scale.csv`` (formula of ``cc_ext.report``: N x mean per mesh + block
measured at N; wall-clock = core-s / 16 + GPU s) and ``results.md``. ICP anchor from the ``scala_ext.csv`` of ``cost_comparison_ext``
(same type of node, job <job>). Checks: GPU embeddings against those of part A (same selection per subject
and topology), d_P and calibrated d_F (c of the arm) on the 1,770 pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import cc

EXPERIMENTS, REPO, VIEW = cc.EXPERIMENTS, cc.REPO, cc.VIEW
EXT = EXPERIMENTS / "runs" / "evidence" / "cost_comparison_ext"
EMB_A = EXPERIMENTS / "runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi"           # cpu_embed.py, hifi3d view
# --arm -> (arm of train_body.sh, label of cpu_embed.py / calib, CPU sampling of the reference embeddings)
ARMS = {"pointnet_pure": ("factorizedpointnetpure", "factorizedpointnetpure", "cuda_replay"),
        "dgcnn_pure": ("factorizeddgcnnpure", "factorizeddgcnnpurenative", "native")}
SCALA_KEY = {"dgcnn_pure": "forma_dgcnn"}                            # row in cost_comparison_ext/scala_ext.csv


def use(arm: str) -> None:
    """Constants of the arm (METH, ARM, LAB, CALIB_A, CPU_SAMP, OUT, SCALE) as module variables."""
    global METH, ARM, LAB, CALIB_A, CPU_SAMP, OUT, SCALE
    d, LAB, CPU_SAMP = ARMS[arm]
    METH, ARM, OUT = arm, EXPERIMENTS / "runs/evidence/trainer_v3/ablations/c3f_runs" / d, EXT / arm
    CALIB_A = EXPERIMENTS / f"runs/evidence/backbone_ablation/compact/calib/{LAB}_s1234/calib.json"
    SCALE = (arm, "nostro_gpu", "nostro")


KEYS = {"nostro_bk32": "nostro_gpu"}                                  # like cc_ext.KEYS
BLOCKS_OF = {"nostro_gpu": "nostro"}
use("pointnet_pure")


def one(hits: list, what: str) -> Path:
    if len(hits) != 1:
        raise SystemExit(f"{what}: {len(hits)} files")
    return hits[0]


def ckpt() -> Path:
    return one(sorted(ARM.glob("v3_*/checkpoints/epoch072_ema.pth")), f"checkpoint {METH} s1234")


def emb_a() -> Path:
    return one(sorted(EMB_A.glob(f"data_*/scale_v3{LAB}fulle072_embed/zs_zeroshot/embeddings.npz")),
               "part A embeddings")


# ------------------------------------------------------------------------------------------- embed

def embed(a) -> None:
    import torch
    torch.set_num_threads(1)
    for p in (REPO / "v2_work" / "potential", cc.TRAINER / "tools", cc.TRAINER):
        sys.path.insert(0, str(p))
    import areanorm_operators as ao
    import build_scale_table as bst
    import factorized_v3 as fz
    import global_v3
    import point_v3
    from model_v3 import build_model_v3
    S = cc.load_sample(a.out)
    u = float(json.loads(bst.FRAMES.read_text())["domains"][VIEW]["u"])
    R = global_v3.rotations()[VIEW]
    ck = ckpt()
    pack = torch.load(ck, map_location="cpu", weights_only=False)
    cargs = argparse.Namespace(**pack["args"])
    if str(getattr(cargs, "backbone", "")) != METH:
        raise SystemExit(f"embed: {ck} is {getattr(cargs, 'backbone', '?')}, not {METH}")

    def load(d):
        m = build_model_v3(cargs, torch.device(d))
        m.load_state_dict(pack["state_dict"], strict=True)
        fz.set_output(m.eval(), "full")
        return m

    m, dev, sync = load("cuda"), torch.device("cuda"), torch.cuda.synchronize
    L0 = float(cargs.global_unit_mm)
    rows, Z, X0 = [], {}, {}
    with torch.no_grad():
        for r in range(a.reps + 1):
            for k in S["timed"]:
                it, topo = cc.item_of(S, k), S["topo"][k]
                t0 = time.perf_counter()
                V, F = ao.load_mesh(S["path"][k])
                t1 = time.perf_counter()
                Vt = torch.as_tensor(V, dtype=torch.float32)
                X = global_v3.apply(Vt, Vt.double().mean(0, keepdim=True), u, R, L0)
                Ft = torch.as_tensor(np.asarray(F), dtype=torch.int64)
                t2 = time.perf_counter()
                sync()
                t3 = time.perf_counter()
                Xd, Fd = X.to(dev), Ft.to(dev)
                sync()
                t4 = time.perf_counter()
                Xc = Xd - m.surface_center(Xd, Fd)
                sync()
                t5 = time.perf_counter()
                P = m.sample_points(Xc, Fd, None, None, centered=True)
                sync()
                t6 = time.perf_counter()
                z = m.embed_points(P.unsqueeze(0), add_noise=False)
                sync()
                t7 = time.perf_counter()
                cc.rec(rows, METH, "mesh", topo, it, r, "cpu", caricamento=t1 - t0, cornice=t2 - t1)
                cc.rec(rows, METH, "mesh", topo, it, r, "gpu", trasferimento=t4 - t3, centratura=t5 - t4,
                       campionamento=t6 - t5, forward=t7 - t6)
                if r == 0:
                    Z[k] = z.squeeze(0).double().cpu().numpy()
                    X0[k] = (X, Ft)
    if CPU_SAMP == "cuda_replay":                 # like the reference embeddings (native: CPU generator, seed 0)
        sys.path.insert(0, str(EXPERIMENTS / "backbone_ablation" / "cpu"))
        from cuda_sampling import install
        install()                                 # point_v3.surface_sample -> rebuilt CUDA draws (part A)
    mc = load("cpu")
    with torch.no_grad():
        Zr = {k: mc(X0[k][0], None, None, None, None, X0[k][1], None, None, add_noise=False).squeeze(0).double().numpy()
              for k in S["timed"]}
    T = S["timed"]
    np.savez(a.out / f"Z_{METH}.npz", Z_gpu=np.stack([Z[k] for k in T]), Z_cpu_ricostruito=np.stack([Zr[k] for k in T]),
             timed=np.asarray(T), subjects=np.asarray([S["subj"][k] for k in T]),
             topologies=np.asarray([S["topo"][k] for k in T]))
    cc.write_part(a.out, "pure", rows, {"ingresso": "vertices and faces; mass, L, evals, evecs, gradX, gradY = None",
                                        "n_points": point_v3.N_POINTS, "seme_eval": point_v3.EVAL_SEED},
                  {"checkpoint": str(ck.relative_to(REPO)), "parametri": sum(p.numel() for p in m.parameters())})


# --------------------------------------------------------------------------------------------- cmp

def cmp(a) -> None:
    sys.path.insert(0, str(cc.TRAINER / "tools"))
    import fact_paired as fp
    src = {METH: (ckpt(), emb_a()), "nostro": (cc.CKPT, cc.EMB_L40S)}
    Z0 = {}
    for m, (_, e) in src.items():
        with np.load(e, allow_pickle=True) as z:
            Z0[m] = np.asarray(z["Z"], np.float64)
    rows, rng = [], np.random.default_rng(cc.SEED)
    for N in a.n_cmp:
        Zn = {m: Z0[m][rng.integers(len(Z0[m]), size=N)] for m in src}
        for r in range(a.reps + 1):
            for m, (ck, _) in src.items():                                 # alternated: same conditions in the round
                t0 = time.perf_counter()
                iu, ju = np.triu_indices(N, 1)
                t1 = time.perf_counter()
                for c in range(0, len(iu), cc.CMP_CHUNK):
                    d = fp.distances(Zn[m], iu[c:c + cc.CMP_CHUNK], ju[c:c + cc.CMP_CHUNK], ck)
                t2 = time.perf_counter()
                cc.rec(rows, m, "blocco", f"N={N}", f"{len(iu)} coppie", r, "cpu", indici=t1 - t0, confronti=t2 - t1)
                del iu, ju, d
                print(f"[cc-pure] cmp {m} N={N} round {r}: {t2 - t1:.2f} s", flush=True)
    cc.write_part(a.out, "cmp_pure", rows, {"Z_dim": {m: int(z.shape[1]) for m, z in Z0.items()}},
                  {"chunk": cc.CMP_CHUNK, "n_cmp": list(a.n_cmp)})


# ------------------------------------------------------------------------------------------ report

def checks(a, S: dict) -> dict:
    """Embeddings of this job against those of part A, per subject and topology."""
    sys.path.insert(0, str(cc.TRAINER / "tools"))
    import fact_paired as fp
    with np.load(a.out / f"Z_{METH}.npz") as z:
        Zg, Zr, T = z["Z_gpu"], z["Z_cpu_ricostruito"], [int(x) for x in z["timed"]]
    with np.load(emb_a(), allow_pickle=True) as e:
        pos = {(str(s), str(t)): n for n, (s, t) in enumerate(zip(e["subjects"], e["topologies"]))}
        ref = np.stack([np.asarray(e["Z"][pos[(S["subj"][k], S["topo"][k])]], np.float64) for k in T])
        same_ck = Path(str(e["checkpoint"])).resolve() == ckpt().resolve()
    cal = json.loads(CALIB_A.read_text())
    iu, ju = np.triu_indices(len(T), 1)
    D = {n: fp.distances(x, iu, ju, ckpt(), cal=(cal["c_median"], cal["c_ls"])) for n, x in
         (("gpu", Zg), ("ricostruito", Zr), ("A", ref))}
    subj = np.asarray([S["subj"][k] for k in T])
    return {"mesh": len(T), "checkpoint_partA_equal": bool(same_ck), "Z_gpu_vs_parteA": cc.maxdiff(Zg, ref),
            "Z_cpu_ricostruito_vs_parteA": cc.maxdiff(Zr, ref), "Z_gpu_vs_cpu_ricostruito": cc.maxdiff(Zg, Zr),
            "log_s_gpu_vs_parteA": cc.maxdiff(Zg[:, 0], ref[:, 0]),
            "dP_gpu_vs_parteA": cc.maxdiff(D["gpu"]["shape"], D["A"]["shape"]),
            "dF_cal_gpu_vs_parteA": cc.maxdiff(D["gpu"]["form_cal"], D["A"]["form_cal"]),
            "dF_cal_ricostruito_vs_parteA": cc.maxdiff(D["ricostruito"]["form_cal"], D["A"]["form_cal"]),
            "dF_cal_parteA_mediana_identita_different": float(np.median(D["A"]["form_cal"][subj[iu] != subj[ju]])),
            "c_median": cal["c_median"]}


def report(a) -> None:
    import pandas as pd
    S = cc.load_sample(a.out)
    parts = {p.stem: json.loads(p.read_text()) for p in sorted((a.out / "parts").glob("*.json")) if p.stem != "sample"}
    df = pd.DataFrame([r for p in parts.values() for r in p["rows"]])
    df["method"] = df["method"].replace(KEYS)
    df.to_csv(a.out / "tempi.csv", index=False)
    it = cc.per_item(df)                                                 # like cc_ext.report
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
            syn.append({"method": m, "level": lv, "phase": ph, "dev": dev, "group": grp, **cc.stats(gg["s"])})
    syn = pd.DataFrame(syn)
    syn.to_csv(a.out / "sintesi.csv", index=False)

    def cell(m, ph, grp="tutti", lv="mesh"):
        r = syn[(syn.method == m) & (syn.level == lv) & (syn.phase == ph) & (syn.group == grp)]
        return r.iloc[0] if len(r) else None

    def mean_of(m, ph):
        r = cell(m, ph)
        return float(r["mean"]) if r is not None else 0.0

    blk = {}                                                             # (method, N) -> CPU s, median of the rounds
    b = it[(it.level == "blocco") & it.group.str.startswith("N=")]
    for (m, grp), g in b.groupby(["method", "group"]):
        blk[(m, int(grp.split("=")[1]))] = float(g["s"].sum())
    ext = pd.read_csv(EXT / "scala_ext.csv")
    sc = []
    for N in cc.N_CMP:
        for m in SCALE:
            cpu = N * mean_of(m, "totale_cpu") + blk[(BLOCKS_OF.get(m, m), N)]
            gpu = N * mean_of(m, "totale_gpu")
            sc.append({"N": N, "pairs": N * (N - 1) // 2, "method": m, "source": "this job", "cpu_core_s": cpu,
                       "gpu_s": gpu, "wall_s_16core_1gpu": cpu / cc.CORES_REF + gpu})
        for m in ("icp_anchor", "nostro_gpu"):
            r = ext[(ext.method == m) & (ext.N == N)].iloc[0]
            sc.append({"N": N, "pairs": int(r.pairs), "method": f"{m} (ext)", "source": "cost_comparison_ext",
                       "cpu_core_s": r.cpu_core_s, "gpu_s": r.gpu_s, "wall_s_16core_1gpu": r.wall_s_16core_1gpu})
    sc = pd.DataFrame(sc)
    ref = sc[sc.method == "nostro_gpu"].set_index("N")["wall_s_16core_1gpu"]
    pp = sc[sc.method == METH].set_index("N")["wall_s_16core_1gpu"]
    sc["ratio_vs_nostro_gpu"] = [r.wall_s_16core_1gpu / ref[r.N] for r in sc.itertuples()]
    sc[f"ratio_vs_{METH}"] = [r.wall_s_16core_1gpu / pp[r.N] for r in sc.itertuples()]
    sc.to_csv(a.out / "scale.csv", index=False)
    if METH in SCALA_KEY:                         # row of the arm in scala_ext.csv (ratios with the anchors there)
        k = SCALA_KEY[METH]
        ext = ext[ext.method != k]
        anc = {m: ext[ext.method == m].set_index("N")["wall_s_16core_1gpu"] for m in ("nostro", "nostro_gpu")}
        new = sc[sc.method == METH][["N", "pairs", "cpu_core_s", "gpu_s", "wall_s_16core_1gpu"]].assign(method=k)
        new["ratio_vs_nostro"] = [r.wall_s_16core_1gpu / anc["nostro"][r.N] for r in new.itertuples()]
        new["ratio_vs_nostro_gpu"] = [r.wall_s_16core_1gpu / anc["nostro_gpu"][r.N] for r in new.itertuples()]
        pd.concat([ext, new[ext.columns]], ignore_index=True).to_csv(EXT / "scala_ext.csv", index=False)
    ck = checks(a, S)
    env = {k: p["env"] for k, p in parts.items()}
    e = env["pure"]
    L = [f"# Cost per comparison: arm {METH} (Compact recipe) against ours with bk32 GPU operators",
         "", "Generated by `experiments/cost_comparison/cc_pure.py report` (definitions in the docstring). Times MEASURED in this "
         "job; the scalability is a linear extrapolation with the formula of `cost_comparison_ext/scala_ext.csv`.", "",
         "## Protocol and hardware", "",
         f"- Sample of `cost_comparison` (`parts/sample.json`): {len(S['timed'])} timed HIFI3D meshes "
         f"({S['n_mesh_per_topology']} per topology original, down8k, up60k). 1 warm-up round excluded + "
         f"{int(df['rep'].max())} timed; per mesh the median of the rounds, then median [IQR] and mean across the meshes.",
         "- CPU with one thread per process; GPU with `torch.cuda.synchronize`. In parallel in the job: `cmp` (one thread) and "
         "`cc.py ops` (one thread) during `embed`; `ours` and `ours --ops-src bk32` after `ops`, on the same GPU in "
         "sequence.",
         f"- Node `{e['host']}`, job {e['job']}; CPU: {e['cpu']}; GPU: {e.get('gpu', '-')}; cores of the job "
         f"{e['cores_job']}. Same type of node as `cost_comparison_ext` (ICP anchor: job <job>, <host>).",
         f"- Checkpoint: `{parts['pure']['checkpoint']}` ({parts['pure']['parametri']:,} parameters).",
         f"- Operators: NONE. `{METH}` receives only vertices and faces (mass, L, evals, evecs, gradX, gradY = None "
         "in the check forward): centre by true area, 2048 points by true area, fixed seed. No eigenvectors, "
         "Laplacian, gradients, npz writing/reading nor scale table (the scale in mm comes from u of the domain).",
         "", "## Per mesh", "", "median [IQR]; mean across the meshes in the last column.", "",
         "| method | phase | dev. | original | down8k | up60k | all | mean |", "|---|---|---|---|---|---|---|---|"]
    for m in SCALE:
        phs = list(dict.fromkeys(it[(it.method == m) & (it.level == "mesh")]["phase"]))
        for ph in phs + ["totale_cpu", "totale_gpu", "totale"]:
            c = cell(m, ph)
            if c is None:
                continue
            cs = [f"{cc.fmt(x['median'])} [{cc.fmt(x['p25'])}, {cc.fmt(x['p75'])}]" if (x := cell(m, ph, g)) is not None
                  else "-" for g in list(cc.TOPOS) + ["tutti"]]
            L.append(f"| {m} | {ph} | {c['dev']} | " + " | ".join(cs) + f" | {cc.fmt(c['mean'])} |")
    L += ["", "`nostro` = CPU operators (reference, measured in parallel with other steps); `nostro_gpu` = bk32 GPU "
          "operators (the anchor).", "", "## Comparisons between codes: all the pairs of N meshes (`fact_paired.distances`, CPU "
          "with one thread, median of the rounds)", "", "| method | N | pairs | CPU | per pair |", "|---|---|---|---|---|"]
    for (m, N), s in sorted(blk.items()):
        P = N * (N - 1) // 2
        L.append(f"| {m} | {N:,} | {P:,} | {cc.fmt(s)} | {cc.fmt(s / P)} |")
    L += ["", "## Scalability (linear EXTRAPOLATION from the measured times)", "",
          f"cost = N x mean per mesh + block of comparisons measured at N (`nostro_gpu` uses the blocks of factorized "
          f"s1234, `nostro`); wall-clock = core-s / {cc.CORES_REF} + GPU s. Rows `(ext)`: `cost_comparison_ext/scala_ext.csv`.",
          "", f"| N | pairs | method | CPU (core-hours) | GPU (hours) | wall-clock, 16 cores + 1 GPU | x nostro_gpu | x {METH} |",
          "|---|---|---|---|---|---|---|---|"]

    def xr(v):
        return f"{v:,.2f}" if v < 10 else f"{v:,.0f}"

    for r in sc.itertuples():
        L.append(f"| {r.N:,} | {r.pairs:,} | {r.method} | {r.cpu_core_s / 3600:,.3g} | {r.gpu_s / 3600:,.3g} | "
                 f"{cc.fmt_h(r.wall_s_16core_1gpu)} | {xr(r.ratio_vs_nostro_gpu)} | {xr(getattr(r, f'ratio_vs_{METH}'))} |")
    z, d = ck["Z_gpu_vs_parteA"], ck["dF_cal_gpu_vs_parteA"]
    L += ["", "## Embedding check", "",
          f"GPU embeddings of this job (frame without operators, native CUDA sampling) against the reference ones "
          f"(`{emb_a().relative_to(REPO)}`: CPU, cached operators and serving frame, CPU sampling "
          f"{CPU_SAMP}), {ck['mesh']} meshes: max |dZ| {z['max_abs']:.2e}; calibrated d_F (c {ck['c_median']:.4f}, "
          f"1,770 pairs) max {d['max_abs']:.2e} (rel. {d['max_rel']:.1e}; median between different identities "
          f"{ck['dF_cal_parteA_mediana_identita_different']:.3f}). Same input on CPU with the {CPU_SAMP} sampling "
          f"against part A (only the frame changes): max |dZ| {ck['Z_cpu_ricostruito_vs_parteA']['max_abs']:.2e}; GPU "
          f"against rebuilt CPU: {ck['Z_gpu_vs_cpu_ricostruito']['max_abs']:.2e}. References (no tolerance "
          "fixed for the point arms in part A): DiffusionNet CPU against GPU in part A 1.1-1.2e-3 (job "
          "<job>); `cc.TOL_Z_GPU` 1e-3; DGCNN with the rebuilt sampling against GPU 9.8e-3 (`peek/bb_cpu`).", "",
          f"- `checks`: `{json.dumps(ck)}`"]
    L += ["", "## Checks of the steps", ""] + [f"- `{k}`: `{json.dumps(p['checks'])}`" for k, p in parts.items()]
    L += ["", "## Environment per step", ""]
    for k, x in env.items():
        L.append(f"- `{k}`: {x['host']}, job {x['job']}, {x.get('gpu', 'no GPU')}, cores {x['cores_job']}, "
                 f"torch {x.get('torch', '-')} ({x.get('torch_threads', '-')} threads), {x['date']}")
    (a.out / "results.md").write_text("\n".join(L) + "\n")
    (a.out / "checks.json").write_text(json.dumps(ck, indent=1) + "\n")
    print(f"[cc-pure] report: {a.out / 'results.md'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "cmp", "report"))
    p.add_argument("--work", type=Path, default=None)
    p.add_argument("--arm", choices=ARMS, default="pointnet_pure")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n-cmp", type=lambda s: tuple(int(x) for x in s.split(",")), default=cc.N_CMP)
    a = p.parse_args()
    use(a.arm)
    a.out = a.out or OUT
    os.environ.setdefault("PYTHONHASHSEED", "0")
    {"embed": embed, "cmp": cmp, "report": report}[a.step](a)


if __name__ == "__main__":
    main()

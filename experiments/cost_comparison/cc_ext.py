#!/usr/bin/env python3
"""Cost per comparison, extension: the competitors of the Ava-256 table that ``cc.py`` did not time, with the SAME
protocol (sample, rounds, one CPU thread per process, ``cc.rec``) and the SAME implementations and configurations of the
benchmark (imported functions, no new tuning). The anchor (ICP + Chamfer, ``cc.py geo``) and ours (``cc.py ops``,
``ours``, ``cmp``) are remeasured in the same job: the ratios with the main measurement declare the comparability
of the hardware, the times are NOT rescaled.

    experiments/outlineB/run_o3d.sh experiments/cost_comparison/cc_ext.py fit --model gnm|flame2023 --work W --out O
    EXPERIMENTS_NV=--nv experiments/outlineB/run_o3d.sh experiments/cost_comparison/cc_ext.py varifold --work W --out O        (GPU)
    experiments/competitors/gw_percettivi/gp_run.sh experiments/cost_comparison/cc_ext.py gw --work W --out O
    EXPERIMENTS_NV=--nv experiments/competitors/gw_percettivi/gp_run.sh experiments/cost_comparison/cc_ext.py perc --work W --out O   (GPU)
    v3_work/unified_gt/run.sh experiments/cost_comparison/cc_ext.py report --out O
    (cc_ext.sbatch: all steps in one job, with the anchor and ours)

**Steps per method** (phases = ``phase`` keys; ``dev`` cpu or gpu):
  * ``fit`` (GNM Head / FLAME 2023, variant B = model in the loop, ``bp_fit_e1._one`` without the surface errors,
    which are diagnostics): per mesh reading (``blmm.work_coords`` mode mm, ``load_raw``), enrolment (``bp.enroll_model``:
    similarity ICP + NICP of the template, and the sample of ``inputs``), variant A (``bp.fit_registered``, start of
    B), variant B (``bp.fit_loop`` with the frozen ``bp.LOOP``), identity mesh (mu + B beta, weighted rigid alignment towards mu,
    centroid size, scale to S(mu): the lines of ``bp.mesh_distances`` for one mesh); per pair the size +
    shape composition (``bp.composition`` with the k of ``calib_e2/k.json``) on the two identity meshes already prepared;
  * ``varifold`` (mm, ``conf_desc.step_varifold``): per mesh ``bp.varifold_measure`` (CPU), transfer and <X, X>
    (``geometric_kernel.inner_products``, kind varifold, sigma ``bp.VARIFOLD_SIGMAS_MM``, block 8192) on GPU; per pair
    <X_a, X_b> on GPU and the distance of ``bp_paired.varifold_distances``;
  * ``gw`` (declared configuration ``gw/pilot_choice.json``: euclid, 128 samples, CG from W2): per mesh
    ``gp_gw._prep`` (reading in mm, size, largest component; FPS and Voronoi weights up to ``N_MAX`` as in the
    benchmark); per pair ``matrix``, ``points`` and ``gw_value`` in mode ``fr`` (the FR reading of the table);
  * ``perc`` (declared variants ``percettivi/pilot_choice.json``: LPIPS and DINOv2 on depth, CLIP and DreamSim on
    shaded): per mesh ``gp_common.mm_mesh`` and the 3 renders ``gp_percettivi.render`` (yaw 0, +-30, mode ``fr``)
    of the variant of the method (renders shared among methods with the same variant: the time enters each of them), then on GPU
    LPIPS = normalized AlexNet features (``lpips_tensor``, ``net.forward``, ``normalize_tensor``), the others =
    ``extractor`` (embedding averaged over the views and renormalized). Per pair: isolated LPIPS on GPU from the features
    (sum_l sum_c w_c ||a - b||^2 / hw, mean over the views: the closed form of ``lpips_matrix``), 1 - cosine for the
    others. Blocks (like ``cc.py cmp``): LPIPS with the Grams of ``lpips_matrix`` on all the pairs of N meshes
    (``N_LPIPS``), 1 - Z Z^T on CPU with one thread for the embeddings (``cc.N_CMP``), vectors drawn with replacement.
    The extractions run on GPU (the benchmark did them on CPU with 32 threads: same models, check of the values).

**Checks**: betas of B against ``fit_e1.npz`` and composition against that of the reference betas; varifold against
the HIFI3D Gram (``baselines_param/hifi3d/varifold_0of1.npz``); GW and perceptual against ``D_fr`` of the plug-ins of
``competitors_new`` (HIFI3D).

**report**: ``tempi.csv``, ``sintesi.csv`` (like ``cc.py report``), ``scala_ext.csv`` (columns of ``scale.csv``;
cost = N x mean per mesh + N(N-1)/2 x mean per pair; for the methods with blocks the block measured at that N, or the
cost per pair of the largest block; ``ratio_vs_nostro`` against ours remeasured in the same job) and
``results.md`` with the ratios of the anchor. Also reads the parts of ``cc.py`` written in ``--out`` by
``cc_ext_prot.sbatch`` (NICP, NoW, ULRSSM) and ``<out>/gpu_bk32/parts/ours_bk32.json`` (``cc_gpu.sbatch`` CC_SRC=bk32),
with the keys of ``KEYS``; extra column ``ratio_vs_nostro_gpu``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import cc

EXPERIMENTS, REPO = cc.EXPERIMENTS, cc.REPO
GP = EXPERIMENTS / "competitors" / "gw_percettivi"
for _p in (EXPERIMENTS / "baselines_param", GP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VIEW = cc.VIEW
OUT = EXPERIMENTS / "runs" / "evidence" / "cost_comparison_ext"
VARIFOLD_BLOCK = 8192                                   # conf_desc.VARIFOLD_BLOCK
N_LPIPS = 600                                            # large LPIPS block (Gram); the other = the timed meshes
FIT_KEY = {"gnm": "gnm_fit", "flame2023": "flame_fit"}  # keys read by the figure script (scala_ext.csv)
EMBED = ("dinov2", "clip", "dreamsim")
METHODS = {"gnm_fit": "GNM fit B (model in the loop), size + shape", "flame_fit": "FLAME 2023 fit B, size + shape",
           "varifold": "Varifold in mm", "gw": "Gromov-Wasserstein (euclid, 128, CG from W2), FR",
           "lpips": "LPIPS on depth renders (3 views)", "dinov2": "DINOv2 on depth renders",
           "clip": "CLIP on shaded renders", "dreamsim": "DreamSim on shaded renders",
           "icp_anchor": "ICP + Chamfer in mm (ANCHOR, cc.py geo remeasured)", "nostro": "ours (remeasured)",
           "nostro_gpu": "ours, GPU operators bk32 (cc.py ours --ops-src bk32)", "now_metrical": "metrical NoW with the detector",
           "nicp_pair": "per-pair NICP in mm", "ulrssm": "per-pair ULRSSM (faces_xyz)"}
# methods of cc.py -> keys of scala_ext.csv (read by the figure script); nostro_gpu uses the blocks of nostro
KEYS = {"icp": "icp_anchor", "now_det": "now_metrical", "nicp": "nicp_pair", "nostro_bk32": "nostro_gpu"}
BLOCKS_OF = {"nostro_gpu": "nostro"}
# (key here, method in the main measurement, subfolder of the main measurement, level, phase)
ANCHORS = (("icp_anchor", "icp", "", "coppia", "totale_cpu"), ("nostro", "nostro", "", "mesh", "totale_cpu"),
           ("nostro", "nostro", "", "mesh", "totale_gpu"), ("nostro_gpu", "nostro_bk32", "gpu_bk32", "mesh", "totale_cpu"),
           ("nostro_gpu", "nostro_bk32", "gpu_bk32", "mesh", "totale_gpu"), ("nicp_pair", "nicp", "", "coppia", "totale_cpu"),
           ("now_metrical", "now_det", "", "mesh", "totale_cpu"), ("now_metrical", "now_det", "", "coppia", "totale_cpu"),
           ("ulrssm", "ulrssm", "", "mesh", "totale_cpu"), ("ulrssm", "ulrssm", "", "mesh", "totale_gpu"),
           ("ulrssm", "ulrssm", "", "coppia", "totale_gpu"))


def key_index(subjects, topologies) -> dict:
    return {(str(s), str(t)): n for n, (s, t) in enumerate(zip(subjects, topologies))}


def sync():
    import torch
    torch.cuda.synchronize()


# --------------------------------------------------------------------------------------- fit of the 3DMMs

_F: dict = {}


def _fit_mesh(k: int):
    """(phases, beta, (S, SR mesh) of identity or None, reason of failure) of a mesh: ``bp_fit_e1._one`` split."""
    import blmm
    import bp
    import bp_fit_e1 as e1
    import run_facebench_remesh as rfr
    S, ctx, prm = _F["S"], _F["ctx"], _F["prm"]
    free = VIEW not in bp.NEUTRAL_VIEWS
    cfg = bp.LOOP[ctx["model"]]
    w = ctx["w_r"]
    wn = w / w.sum()
    m = wn @ ctx["mu_r"]
    p = S["path"][k]
    t0 = time.perf_counter()
    X, _ = blmm.work_coords(VIEW, "mm", p, prm)                         # the lines of bp_fit_e1.inputs
    _, Fin = blmm.load_raw(p)
    t1 = time.perf_counter()
    seed = blmm.mesh_seed(S["subj"][k], S["topo"][k])
    Y, _ = bp.enroll_model(X, seed, ctx)
    Vin, Xs = X * ctx["L"], rfr.sample_pts(X, bp.N_POINTS, seed) * ctx["L"]
    t2 = time.perf_counter()
    why, beta, ident, t3 = "", np.full(ctx["k_id"], np.nan), None, None
    try:
        fa = bp.fit_registered(Y, ctx, free)
        t3 = time.perf_counter()
        why = e1.failure(fa)
        if not why:
            fb = bp.fit_loop(Vin, Fin, Xs, fa, ctx, free, cfg["sigma"], cfg["tau"], cfg["iters"])
            why = e1.failure(fb, loop=True)
    except Exception as exc:  # noqa: BLE001  (like _one: the mesh stays NaN, counted; the time spent stays)
        why = f"{type(exc).__name__}: {exc}"
    t4 = time.perf_counter()
    t3 = t4 if t3 is None else t3                                       # A failed with an exception: everything in fit_A
    if not why:
        beta = np.asarray(fb["beta"], np.float64)
        a = bp.weighted_rigid_to(bp.identity_meshes(beta[None], ctx), ctx["mu_r"], w)[0]   # = bp.mesh_distances
        Sz = float(np.sqrt(wn @ ((a - m) ** 2).sum(-1)))
        ident = (Sz, m + (a - m) * (_F["cs_mu"] / Sz))
    t5 = time.perf_counter()
    return dict(caricamento=t1 - t0, iscrizione=t2 - t1, fit_A=t3 - t2, fit_B=t4 - t3, mesh_identita=t5 - t4), \
        beta, ident, why


def _fit_task(k):
    return k, _fit_mesh(k)


def fit(a) -> None:
    import multiprocessing as mp
    import blmm
    import bp
    S = cc.load_sample(a.out)
    for k in S["meshes"]:
        if Path(blmm.mesh_path(VIEW, S["subj"][k], S["topo"][k])).resolve() != S["path"][k].resolve():
            raise SystemExit("fit: meshes of the sample different from blmm.mesh_path")
    prm = blmm.params()
    root = bp.out_dir(VIEW, a.model)
    with np.load(root / "fit.npz") as z:
        ctx = bp.context(VIEW, a.model, np.asarray(z["region_vertices"]), prm)
    kc = json.loads((bp.OUT_ROOT / "calib_e2" / "k.json").read_text())[a.model]["k_median"]   # bp_paired_e2.k_values
    _F.update(S=S, ctx=ctx, prm=prm, cs_mu=bp.identity_sizes(np.zeros((1, ctx["k_id"])), ctx)[0])
    meth = FIT_KEY[a.model]
    rows, R, failed = [], {}, set()
    with mp.get_context("fork").Pool(a.pool) as pool:                  # round 0 (excluded): all the meshes, in parallel
        for k, res in pool.imap(_fit_task, S["meshes"], chunksize=1):
            R[k] = res
            cc.rec(rows, meth, "mesh", S["topo"][k], cc.item_of(S, k), 0, "cpu", **res[0])
    for r in range(1, a.reps + 1):
        for k in S["timed"]:
            ph, _, _, why = _fit_mesh(k)
            cc.rec(rows, meth, "mesh", S["topo"][k], cc.item_of(S, k), r, "cpu", **ph)
            if why:
                failed.add(f"{cc.item_of(S, k)}: {why}")
    failed |= {f"{cc.item_of(S, k)}: {x[3]}" for k, x in R.items() if x[3]}
    sw = np.sqrt(ctx["w_r"] / ctx["w_r"].sum())
    got = []
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            A, B = R[pa][2], R[pb][2]
            t0 = time.perf_counter()
            if A is None or B is None:
                d = np.nan
            else:                                                      # bp.composition on a pair
                dP = float(np.sqrt(((sw[:, None] * (A[1] - B[1])) ** 2).sum())) / _F["cs_mu"]
                d = float(np.sqrt((A[0] - B[0]) ** 2 + A[0] * B[0] * (kc * dP) ** 2))
            cc.rec(rows, meth, "coppia", typ, cc.pair_item(S, pa, pb), r, "cpu", taglia_e_forma=time.perf_counter() - t0)
            if r == 0:
                got.append(d)
    with np.load(root / "fit_e1.npz") as z:                            # reference: betas of B and composition
        pos = key_index(z["subjects"], z["topologies"])
        vb = np.asarray(z["vb_beta"], np.float64)
    idx = {k: pos[(S["subj"][k], S["topo"][k])] for k in S["meshes"]}
    ref = []
    for pa, pb, _ in S["pairs"]:
        b2 = vb[[idx[pa], idx[pb]]]
        ref.append(bp.composition(bp.identity_sizes(b2, ctx), bp.mesh_distances(b2, ctx)["sr"], ctx, kc)[0, 1])
    ck = {"beta_B_vs_fit_e1": cc.maxdiff(np.stack([R[k][1] for k in S["meshes"]]), vb[[idx[k] for k in S["meshes"]]]),
          "taglia_forma_vs_fit_e1": cc.maxdiff(got, ref), "k": kc, "loop": bp.LOOP[a.model], "fallite": sorted(failed)}
    cc.write_part(a.out, meth, rows, ck, {"pool_giro0": a.pool})


# ------------------------------------------------------------------------------------------ varifold

def varifold(a) -> None:
    import torch
    import bp
    torch.set_num_threads(1)
    sys.path.insert(0, str(EXPERIMENTS / "baselines"))
    import geometric_kernel as gk
    from geometric_matrix import to_device
    S = cc.load_sample(a.out)
    sig = bp.VARIFOLD_SIGMAS_MM

    def ip(x, y):
        return gk.inner_products(x, y, sig, kinds=("varifold",), block=VARIFOLD_BLOCK)["varifold"].cpu().numpy()

    rows, M = [], {}
    for r, k in cc.mesh_rounds(S, a.reps):
        t0 = time.perf_counter()
        m = bp.varifold_measure(VIEW, S["path"][k])
        t1 = time.perf_counter()
        md = to_device(m, "cuda")
        sync()
        t2 = time.perf_counter()
        g = ip(md, md)                                                 # .cpu() synchronizes
        t3 = time.perf_counter()
        cc.rec(rows, "varifold", "mesh", S["topo"][k], cc.item_of(S, k), r, "cpu", misura=t1 - t0)
        cc.rec(rows, "varifold", "mesh", S["topo"][k], cc.item_of(S, k), r, "gpu", trasferimento=t2 - t1,
               prodotto_proprio=t3 - t2)
        if r == 0:
            M[k] = (md, g)
    got = []
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            sync()
            t0 = time.perf_counter()
            d = float(np.sqrt(np.clip(M[pa][1] + M[pb][1] - 2.0 * ip(M[pa][0], M[pb][0]), 0.0, None).sum()))
            cc.rec(rows, "varifold", "coppia", typ, cc.pair_item(S, pa, pb), r, "gpu", prodotto_e_distanza=time.perf_counter() - t0)
            if r == 0:
                got.append(d)
    with np.load(bp.out_dir(VIEW) / "varifold_0of1.npz") as z:
        pos = key_index(z["subjects"], z["topologies"])
        G = np.asarray(z["G"], np.float64)
    ref = []
    for pa, pb, _ in S["pairs"]:
        i, j = pos[(S["subj"][pa], S["topo"][pa])], pos[(S["subj"][pb], S["topo"][pb])]
        ref.append(float(np.sqrt(np.clip(G[:, i, i] + G[:, j, j] - 2.0 * G[:, i, j], 0.0, None).sum())))
    cc.write_part(a.out, "varifold", rows, {"varifold_vs_gram_hifi3d": cc.maxdiff(got, ref), "block": VARIFOLD_BLOCK,
                                            "atomi_mediana": int(np.median([len(x[0]["areas"]) for x in M.values()]))})


# ------------------------------------------------------------------------------------------------ GW

def gw(a) -> None:
    import gp_common as gc
    import gp_gw
    S = cc.load_sample(a.out)
    v = gc.view(VIEW)
    vpath = {(s, t): p for s, t, p in v["items"]}
    if any(Path(vpath[(S["subj"][k], S["topo"][k])]).resolve() != S["path"][k].resolve() for k in S["meshes"]):
        raise SystemExit("gw: view with meshes different from the sample")
    metric, n, solver = gp_gw.choice()["config"].split("|")
    n = int(n)
    gp_gw._C["view"] = v
    rows, R = [], {}
    for r, k in cc.mesh_rounds(S, a.reps):
        t0 = time.perf_counter()
        o = gp_gw._prep((k, S["path"][k], False))
        w = time.perf_counter() - t0
        if o["fail"]:
            raise SystemExit(f"gw: mesh {cc.item_of(S, k)} failed: {o['fail']}")
        cc.rec(rows, "gw", "mesh", S["topo"][k], cc.item_of(S, k), r, "cpu", caricamento_e_taglia=o["t"][0],
               campioni_e_pesi=o["t"][1], resto=w - o["t"][:2].sum())
        if r == 0:
            R[k] = o
    loc = {k: q for q, k in enumerate(S["meshes"])}                     # the dictionary of load_prep, rows = loc
    P = {"X": np.stack([np.pad(R[k]["X"], ((0, gp_gw.N_MAX - len(R[k]["X"])), (0, 0)), constant_values=np.nan)
                        for k in S["meshes"]]),
         f"p{n}": np.stack([R[k]["P"][n] for k in S["meshes"]]), "cs": np.asarray([R[k]["cs"] for k in S["meshes"]]),
         "L": v["L"], "cs_ref": v["cs_ref"]}
    got = []
    for r in range(a.reps + 1):
        for pa, pb, typ in S["pairs"]:
            x, y = loc[pa], loc[pb]
            t0 = time.perf_counter()
            g = gp_gw.gw_value(gp_gw.matrix(P, x, metric, n, "fr"), gp_gw.matrix(P, y, metric, n, "fr"), P[f"p{n}"][x],
                               P[f"p{n}"][y], solver, gp_gw.points(P, x, n, "fr"), gp_gw.points(P, y, n, "fr"))
            d = 0.5 * np.sqrt(max(g, 0.0)) * float(P["L"])
            cc.rec(rows, "gw", "coppia", typ, cc.pair_item(S, pa, pb), r, "cpu", gw_fr=time.perf_counter() - t0)
            if r == 0:
                got.append(d)
    ref = plugin_ref("gw", gp_gw.tag(gp_gw.choice()["config"]), S)
    cc.write_part(a.out, "gw", rows, {"gw_fr_vs_plugin": cc.maxdiff(got, ref), "config": gp_gw.choice()["config"],
                                      "mode": "fr (FR reading of the table; sr would be a second solve)"})


def plugin_ref(method: str, variant: str, S: dict) -> list:
    """D_fr of the competitors_new plug-in (HIFI3D) on the pairs of the sample."""
    import gp_common as gc
    z = gc.read_view(method, variant, VIEW)
    pos = key_index(z["subjects"], z["topologies"])
    return [float(z["D_fr"][pos[(S["subj"][pa], S["topo"][pa])], pos[(S["subj"][pb], S["topo"][pb])]])
            for pa, pb, _ in S["pairs"]]


# ------------------------------------------------------------------------------------------ perceptual

_R: dict = {}


def _render_task(k):
    """Renders of the mesh in the variants ``_R["variants"]`` (3 views, mode fr) with the times."""
    import gp_common as gc
    import gp_percettivi as gpp
    t0 = time.perf_counter()
    V, F, _ = gc.mm_mesh(_R["view"], _R["S"]["path"][k])
    out = {"caricamento": time.perf_counter() - t0, "img": {}, "t": {}}
    for var in _R["variants"]:
        t0 = time.perf_counter()
        out["img"][var] = np.stack([gpp.render(V, F, yaw, _R["H"], var)[0] for yaw in gpp.YAWS])
        out["t"][var] = time.perf_counter() - t0
    return k, out


def perc(a) -> None:
    import multiprocessing as mp
    import torch
    import gp_common as gc
    import gp_percettivi as gpp
    import lpips
    torch.set_num_threads(1)
    S = cc.load_sample(a.out)
    v = gc.view(VIEW)
    vpath = {(s, t): p for s, t, p in v["items"]}
    if any(Path(vpath[(S["subj"][k], S["topo"][k])]).resolve() != S["path"][k].resolve() for k in S["meshes"]):
        raise SystemExit("perc: view with meshes different from the sample")
    choice = json.loads((gpp.PERC / "pilot_choice.json").read_text())["choice"]
    _R.update(view=v, S=S, H=gpp.camera(v), variants=sorted(set(choice.values())))
    rows, IMG = [], {}

    def rec_render(r, k, o):
        for meth, var in choice.items():
            cc.rec(rows, meth, "mesh", S["topo"][k], cc.item_of(S, k), r, "cpu", caricamento=o["caricamento"],
                   render=o["t"][var])

    with mp.get_context("fork").Pool(a.pool) as pool:                  # round 0 (excluded): all the meshes, in parallel
        for k, o in pool.imap(_render_task, S["meshes"], chunksize=1):
            rec_render(0, k, o)
            IMG[k] = o["img"]
    for r in range(1, a.reps + 1):
        for k in S["timed"]:
            rec_render(r, *_render_task(k))
    dev = "cuda"
    model = gpp.lpips_model(dev)
    W = [model.lins[q].model[-1].weight.view(1, -1, 1, 1) for q in range(len(model.lins))]
    ex = {name: gpp.extractor(name, dev) for name in EMBED}

    def lp(fa, fb):
        """LPIPS between two meshes from the features (list per layer, (3 views, C, h, w)), mean over the views."""
        return sum(((x - y) ** 2 * w).sum((1, 2, 3)) / (x.shape[2] * x.shape[3])
                   for x, y, w in zip(fa, fb, W)).double().mean().item()

    FE, Z = {}, {name: {} for name in EMBED}
    with torch.no_grad():
        for r, k in cc.mesh_rounds(S, a.reps):
            sync()
            t0 = time.perf_counter()
            f = model.net.forward(model.scaling_layer(gpp.lpips_tensor(IMG[k][choice["lpips"]], dev)))
            f = [lpips.normalize_tensor(x) for x in f]
            sync()
            cc.rec(rows, "lpips", "mesh", S["topo"][k], cc.item_of(S, k), r, "gpu", feature=time.perf_counter() - t0)
            if r == 0:
                FE[k] = f
            for name in EMBED:
                sync()
                t0 = time.perf_counter()
                e = ex[name](IMG[k][choice[name]]).astype(np.float64).mean(0)
                e /= max(np.linalg.norm(e), 1e-9)
                sync()
                cc.rec(rows, name, "mesh", S["topo"][k], cc.item_of(S, k), r, "gpu", embedding=time.perf_counter() - t0)
                if r == 0:
                    Z[name][k] = e
        got = {m: [] for m in choice}
        for r in range(a.reps + 1):
            for pa, pb, typ in S["pairs"]:
                sync()
                t0 = time.perf_counter()
                d = lp(FE[pa], FE[pb])
                cc.rec(rows, "lpips", "coppia", typ, cc.pair_item(S, pa, pb), r, "gpu", distanza=time.perf_counter() - t0)
                if r == 0:
                    got["lpips"].append(d)
                for name in EMBED:
                    t0 = time.perf_counter()
                    d = max(1.0 - float(Z[name][pa] @ Z[name][pb]), 0.0)
                    cc.rec(rows, name, "coppia", typ, cc.pair_item(S, pa, pb), r, "cpu", distanza=time.perf_counter() - t0)
                    if r == 0:
                        got[name].append(d)
        # LPIPS blocks: the Grams of lpips_matrix on all the pairs of N meshes (features already on the device)
        rng = np.random.default_rng(cc.SEED)
        T = S["timed"]
        for N in (len(T), N_LPIPS):
            sel = [T[q] for q in (np.arange(N) if N == len(T) else rng.integers(len(T), size=N))]
            L = [torch.cat([FE[k][q] for k in sel]) for q in range(len(W))]     # (N x 3 views, C, h, w)
            for r in range(a.reps + 1):
                sync()
                t0 = time.perf_counter()
                D = torch.zeros((len(gpp.YAWS), N, N), dtype=torch.float64, device=dev)
                for y in range(len(gpp.YAWS)):
                    for A, w in zip(L, W):
                        Ay = A[y::len(gpp.YAWS)]
                        Gk = ((Ay * w).flatten(1).double() @ Ay.flatten(1).double().T) / (Ay.shape[2] * Ay.shape[3])
                        dg = torch.diag(Gk)
                        D[y] += dg[:, None] + dg[None, :] - 2.0 * Gk
                Dm = D.clamp_min(0.0).mean(0).cpu().numpy()
                cc.rec(rows, "lpips", "blocco", f"N={N}", f"{N * (N - 1) // 2} coppie", r, "gpu",
                       confronti=time.perf_counter() - t0)
            del L, D
            if N == len(T):                                            # Gram against the isolated pairs, same features
                iu, ju = np.triu_indices(N, 1)
                iso = [lp(FE[sel[i]], FE[sel[j]]) for i, j in zip(iu[:200], ju[:200])]
                gram_vs_iso = cc.maxdiff(Dm[iu[:200], ju[:200]], iso)
    # embedding blocks: 1 - Z Z^T on CPU with one thread (the rule of gp_percettivi.run_view)
    for name in EMBED:
        Z0 = np.stack([Z[name][k] for k in S["timed"]])
        for N in cc.N_CMP:
            Zn = Z0[rng.integers(len(Z0), size=N)]
            for r in range(a.reps + 1):
                t0 = time.perf_counter()
                M = np.clip(1.0 - Zn @ Zn.T, 0.0, None)
                cc.rec(rows, name, "blocco", f"N={N}", f"{N * (N - 1) // 2} coppie", r, "cpu",
                       confronti=time.perf_counter() - t0)
                del M
    ck = {f"{m}_fr_vs_plugin_{choice[m]}": cc.maxdiff(got[m], plugin_ref(m, choice[m], S)) for m in choice}
    ck.update(lpips_gram_vs_isolata=gram_vs_iso, varianti=choice, device_estrazione=torch.cuda.get_device_name(0),
              dim_embedding={m: int(len(next(iter(Z[m].values())))) for m in EMBED})
    cc.write_part(a.out, "perc", rows, ck, {"pool_giro0": a.pool})


# ------------------------------------------------------------------------------------------- report

def report(a) -> None:
    import pandas as pd
    parts = {p.stem: json.loads(p.read_text()) for p in sorted((a.out / "parts").glob("*.json")) if p.stem != "sample"}
    bk = a.out / "gpu_bk32" / "parts" / "ours_bk32.json"              # cc_gpu.sbatch CC_SRC=bk32 (the other files: reference)
    if bk.exists():
        parts["ours_bk32"] = json.loads(bk.read_text())
    S = json.loads((a.out / "parts" / "sample.json").read_text())
    df = pd.DataFrame([r for p in parts.values() for r in p["rows"]])
    df["method"] = df["method"].replace(KEYS)
    df.to_csv(a.out / "tempi.csv", index=False)
    it = cc.per_item(df)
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

    def cell(m, lv, ph, grp="tutti"):
        r = syn[(syn.method == m) & (syn.level == lv) & (syn.phase == ph) & (syn.group == grp)]
        return r.iloc[0] if len(r) else None

    def mean_of(m, lv, ph):
        r = cell(m, lv, ph)
        return float(r["mean"]) if r is not None else 0.0

    # blocks: (method, N) -> (CPU s, GPU s), median of the rounds; ours = indices + comparisons (like cc.report)
    blk = {}
    b = it[(it.level == "blocco") & it.group.str.startswith("N=")]
    for (m, grp, dev), g in b.groupby(["method", "group", "dev"]):
        c = blk.setdefault((m, int(grp.split("=")[1])), [0.0, 0.0])
        c[dev == "gpu"] += float(g["s"].sum())
    methods = [m for m in METHODS if m in set(it.method)]

    def pair_cost(m, N):
        """(CPU s, GPU s) of the comparisons of N meshes: the block at N, or the cost per pair of the largest block x P, or the
        mean per isolated pair x P."""
        P = N * (N - 1) / 2
        m = BLOCKS_OF.get(m, m)
        if (m, N) in blk:
            return tuple(blk[(m, N)])
        Ns = [n for (x, n) in blk if x == m]
        if Ns:
            nb = max(Ns)
            return tuple(x * P / (nb * (nb - 1) / 2) for x in blk[(m, nb)])
        return P * mean_of(m, "coppia", "totale_cpu"), P * mean_of(m, "coppia", "totale_gpu")

    sc = []
    for N in cc.N_CMP:
        for m in methods:
            pc, pg = pair_cost(m, N)
            cpu = N * mean_of(m, "mesh", "totale_cpu") + pc
            gpu = N * mean_of(m, "mesh", "totale_gpu") + pg
            sc.append({"N": N, "pairs": int(N * (N - 1) / 2), "method": m, "cpu_core_s": cpu, "gpu_s": gpu,
                       "wall_s_16core_1gpu": cpu / cc.CORES_REF + gpu})
    sc = pd.DataFrame(sc)
    ours = sc[sc.method == "nostro"].set_index("N")["wall_s_16core_1gpu"]
    sc["ratio_vs_nostro"] = [r.wall_s_16core_1gpu / ours.get(r.N, np.nan) for r in sc.itertuples()]
    if "nostro_gpu" in methods:                                        # column at the end: the first ones stay those of scale.csv
        og = sc[sc.method == "nostro_gpu"].set_index("N")["wall_s_16core_1gpu"]
        sc["ratio_vs_nostro_gpu"] = [r.wall_s_16core_1gpu / og.get(r.N, np.nan) for r in sc.itertuples()]
    sc.to_csv(a.out / "scala_ext.csv", index=False)

    # anchor: same methods in the main measurement (L40S)
    def main_cell(m, sub, lv, ph):
        main = pd.read_csv(cc.OUT / sub / "sintesi.csv")
        r = main[(main.method == m) & (main.level == lv) & (main.phase == ph) & (main.group == "tutti")]
        return r.iloc[0] if len(r) else None

    anchors = []
    for m, mm, sub, lv, ph in ANCHORS:
        x, y = cell(m, lv, ph), main_cell(mm, sub, lv, ph)
        if x is not None and y is not None:
            anchors.append((m, lv, ph, x, y))
    env = {k: p["env"] for k, p in parts.items()}
    e0 = env.get("icp") or next(iter(env.values()))
    gpu = ", ".join(sorted({e["gpu"] for e in env.values() if e.get("gpu")})) or "-"
    nodes = ", ".join(f"`{h}` job {j}" for h, j in sorted({(e["host"], e["job"]) for e in env.values()}))
    me = json.loads((cc.OUT / "parts" / "icp.json").read_text())["env"]
    L = ["# Cost per comparison, extension: the competitors of the Ava-256 table not timed", "",
         "Generated by `experiments/cost_comparison/cc_ext.py report` (definitions in the docstring). Times MEASURED in this job; "
         "the projections are a linear extrapolation from the measured times, with the formula of `scale.csv`.", "",
         "## Protocol", "",
         f"- The same sample as `cost_comparison` (`parts/sample.json`): HIFI3D, {len(S['pairs'])} pairs "
         f"({S['n_pairs_per_type']} per type original-down8k, original-up60k, down8k-up60k), {len(S['timed'])} meshes "
         f"timed for the per-mesh times ({S['n_mesh_per_topology']} per topology). 1 warm-up round excluded + "
         f"{int(df['rep'].max())} timed; per element the median of the rounds, then median [IQR] and mean across the "
         "elements.",
         "- CPU with one thread per process; GPU with `torch.cuda.synchronize`. Chains in parallel in the job (GNM fit, "
         "FLAME fit, GW, ICP anchor, GPU chain), as in the main measurement. NICP, NoW and ULRSSM (`cc_ext_prot.sbatch`) and "
         "ours with the bk32 GPU operators (`cc_gpu.sbatch`, CC_SRC=bk32) in two separate jobs on the same type of "
         "node, code of `cc.py` unchanged.",
         "- Implementations and configurations of the benchmark, imported: no new tuning. The perceptual extractions run "
         "on GPU (the benchmark computed them on CPU: same models, check of the values below).", "",
         "## Hardware and anchor", "",
         f"- Here: {nodes} (same type of node); CPU: {e0['cpu']}; GPU: {gpu}. Cores per job in \"Environment per step\".",
         f"- Main measurement (`scale.csv`): node `{me['host']}`, job {me['job']}; CPU: {me['cpu']}; GPU: NVIDIA L40S.", "",
         "Ratio this job / main measurement on the same steps (same code; > 1 = slower here). The times of "
         "this file are NOT rescaled.", "",
         "| method | level | phase | mean here | main mean | ratio of means | median here | main median | "
         "ratio of medians |", "|---|---|---|---|---|---|---|---|---|"]
    for m, lv, ph, x, y in anchors:
        L.append(f"| {m} | {lv} | {ph} | {cc.fmt(x['mean'])} | {cc.fmt(y['mean'])} | {x['mean'] / y['mean']:.2f} | "
                 f"{cc.fmt(x['median'])} | {cc.fmt(y['median'])} | {x['median'] / y['median']:.2f} |")
    for m, mm, sub in sorted({(m, mm, sub) for m, mm, sub, _, _ in ANCHORS}):
        msc = pd.read_csv(cc.OUT / sub / "scale.csv")
        x, y = sc[(sc.method == m) & (sc.N == 10000)], msc[(msc.method == mm) & (msc.N == 10000)]
        if len(x) and len(y):
            L.append(f"\nProjection at N = 10,000, {m}: here {cc.fmt_h(x.iloc[0].wall_s_16core_1gpu)}, main "
                     f"{cc.fmt_h(y.iloc[0].wall_s_16core_1gpu)} (ratio {x.iloc[0].wall_s_16core_1gpu / y.iloc[0].wall_s_16core_1gpu:.2f}).")

    def table(level, groups, title):
        out = ["", f"## {title}", "", "median [IQR]; mean across the elements in the last column.", "",
               "| method | phase | dev. | " + " | ".join(groups) + " | mean (all) |",
               "|---|---|---|" + "---|" * (len(groups) + 1)]
        for m in methods:
            phs = list(dict.fromkeys(it[(it.method == m) & (it.level == level)]["phase"]))
            for ph in phs + ["totale_cpu", "totale_gpu", "totale"]:
                if cell(m, level, ph) is None:
                    continue
                cs = []
                for g in groups:
                    c = cell(m, level, ph, g)
                    cs.append(f"{cc.fmt(c['median'])} [{cc.fmt(c['p25'])}, {cc.fmt(c['p75'])}]" if c is not None else "-")
                out.append(f"| {m} | {ph} | {cell(m, level, ph)['dev']} | " + " | ".join(cs) +
                           f" | {cc.fmt(cell(m, level, ph)['mean'])} |")
        return out

    L += table("mesh", list(cc.TOPOS) + ["tutti"], "Per mesh (once per mesh)")
    L += table("coppia", [f"{x}-{y}" for x, y in cc.TYPES] + ["tutti"], "Per isolated pair (the two meshes already prepared)")
    L += ["", "## Blocks: all the pairs of N meshes (median of the rounds)", "", "| method | N | pairs | CPU | GPU | per pair |",
          "|---|---|---|---|---|---|"]
    for (m, N), (c, g) in sorted(blk.items()):
        P = N * (N - 1) // 2
        L.append(f"| {m} | {N:,} | {P:,} | {cc.fmt(c)} | {cc.fmt(g)} | {cc.fmt((c + g) / P)} |")
    L += ["", "## Scalability: all the pairs of N meshes (linear EXTRAPOLATION from the measured times)", "",
          "cost = N x (mean per mesh) + comparisons; comparisons = the block measured at that N if present, otherwise the cost "
          "per pair of the largest block of the method x N(N-1)/2 (LPIPS: Gram at N = 600; DINOv2, CLIP, DreamSim and "
          "nostro and nostro_gpu: blocks of nostro at 100, 1,000, 10,000), otherwise the mean per isolated pair x N(N-1)/2. Wall-clock = core-s / "
          f"{cc.CORES_REF} + GPU s (GPU in series). `x nostro` against ours REMEASURED in this job.", "",
          "| N | pairs | method | CPU (core-hours) | GPU (hours) | wall-clock, 16 cores + 1 GPU | x nostro | x nostro_gpu |",
          "|---|---|---|---|---|---|---|---|"]

    def xr(v):
        return "-" if not np.isfinite(v) else f"{v:,.2f}" if v < 10 else f"{v:,.0f}"

    for r in sc.itertuples():
        L.append(f"| {r.N:,} | {r.pairs:,} | {r.method} | {r.cpu_core_s / 3600:,.3g} | {r.gpu_s / 3600:,.3g} | "
                 f"{cc.fmt_h(r.wall_s_16core_1gpu)} | {xr(r.ratio_vs_nostro)} | "
                 f"{xr(getattr(r, 'ratio_vs_nostro_gpu', np.nan))} |")
    L += ["", "## Reproduction checks", ""] + [f"- `{k}`: `{json.dumps(p['checks'])}`" for k, p in parts.items()]
    L += ["", "## Environment per step", ""]
    for k, e in env.items():
        L.append(f"- `{k}`: {e['host']}, job {e['job']}, {e.get('gpu', 'no GPU')}, cores {e['cores_job']}, "
                 f"torch {e.get('torch', '-')} ({e.get('torch_threads', '-')} threads), {e['date']}")
    (a.out / "results.md").write_text("\n".join(L) + "\n")
    print(f"[cc-ext] report: {a.out / 'results.md'}", flush=True)


# ------------------------------------------------------------------------------------- break-even

def breakeven(a) -> None:
    """Break-even point and isolated pair from the means already measured (``sintesi.csv``), with the formulas of
    ``cc.gpu_section``: N* = 1 + 2 (m_o - m_x) / (c_x - c_o) (m = per mesh, c = per pair; ours per pair =
    block at N = 10,000 / P), wall-clock (core-s / 16 + GPU s) and summed resources (core-s + GPU s); isolated pair = 2 x
    per mesh + per pair. Here (Xeon 8168 + V100) and, as reference, the main measurement (L40S: ``nostro``,
    ``gpu`` = E10 bk, ``gpu_bk32``). Outputs ``breakeven.md``, ``breakeven.csv``, ``coppia_isolata.csv``."""
    import pandas as pd
    P10 = 10000 * 9999 / 2

    def means(path: Path, keys: dict) -> dict:
        """{key: (mc, mg, pc, pg)} from the ``tutti`` rows of a summary; ours per pair from the 10,000 block."""
        syn = pd.read_csv(path)

        def v(m, lv, ph, grp="tutti", col="mean"):
            r = syn[(syn.method == m) & (syn.level == lv) & (syn.phase == ph) & (syn.group == grp)]
            return float(r.iloc[0][col]) if len(r) else 0.0

        return {k: (v(m, "mesh", "totale_cpu"), v(m, "mesh", "totale_gpu"), v(m, "coppia", "totale_cpu"),
                    v(m, "coppia", "totale_gpu")) for k, m in keys.items()}

    here = means(a.out / "sintesi.csv", {k: k for k in ("nostro", "nostro_gpu", "icp_anchor", "gnm_fit", "flame_fit")})
    syn = pd.read_csv(a.out / "sintesi.csv")
    r = syn[(syn.method == "nostro") & (syn.level == "blocco") & (syn.phase == "totale_cpu") & (syn.group == "N=10000")]
    cmp_here = float(r.iloc[0]["median"]) / P10
    for k in ("nostro", "nostro_gpu"):
        here[k] = here[k][:2] + (cmp_here, 0.0)
    main = means(cc.OUT / "sintesi.csv", {"nostro": "nostro", "icp_anchor": "icp"})
    main.update(means(cc.OUT / "gpu" / "sintesi.csv", {"nostro_gpu_bk": "nostro_gpu"}))
    main.update(means(cc.OUT / "gpu_bk32" / "sintesi.csv", {"nostro_gpu": "nostro_bk32"}))
    syn = pd.read_csv(cc.OUT / "sintesi.csv")
    r = syn[(syn.method == "nostro") & (syn.level == "blocco") & (syn.phase.isin(["indici", "confronti"])) &
            (syn.group == "N=10000")]
    cmp_main = float(r["median"].sum()) / P10
    for k in ("nostro", "nostro_gpu", "nostro_gpu_bk"):
        main[k] = main[k][:2] + (cmp_main, 0.0)

    def nstar(o, x, f):
        """N* (float), +inf if ours never breaks even, 1 if it costs less already from one pair."""
        num, den = f(o[0], o[1]) - f(x[0], x[1]), f(x[2], x[3]) - f(o[2], o[3])
        if den <= 0:
            return np.inf if num > 0 else 1.0
        return max(1.0 + 2.0 * num / den, 1.0)

    models = {"a_muro": lambda c, g: c / cc.CORES_REF + g, "sommato": lambda c, g: c + g}
    rows, iso = [], []
    for hw, M in (("Xeon 8168 + V100 (this file)", here), ("EPYC 9354 + L40S (main measurement)", main)):
        for o in ("nostro_gpu", "nostro_gpu_bk", "nostro"):
            if o not in M:
                continue
            for x in ("icp_anchor", "gnm_fit", "flame_fit"):
                if x in M:
                    rows.append({"hardware": hw, "nostro": o, "contro": x,
                                 **{f"N_star_{k}": nstar(M[o], M[x], f) for k, f in models.items()}})
        for k, (mc, mg, pc, pg) in M.items():
            iso.append({"hardware": hw, "metodo": k, "cpu_s": 2 * mc + pc, "gpu_s": 2 * mg + pg,
                        "somma_s": 2 * (mc + mg) + pc + pg, "a_muro_s": 2 * mc + pc + 2 * mg + pg})
    rows, iso = pd.DataFrame(rows), pd.DataFrame(iso)
    rows.to_csv(a.out / "breakeven.csv", index=False)
    iso.to_csv(a.out / "coppia_isolata.csv", index=False)

    def fn(v):
        return "never" if not np.isfinite(v) else "from the start (N = 2)" if v <= 2 else f"{v:,.1f}"

    L = ["# Break-even point and isolated pair (from the measured times)", "",
         "Generated by `cc_ext.py breakeven` (formulas of `cc.gpu_section`, the same as the main measurement). No "
         "new measurement: means per mesh and per pair of `sintesi.csv`; ours per pair = block at N = 10,000 / "
         f"pairs ({cc.fmt(cmp_here)} here, {cc.fmt(cmp_main)} in the main measurement).", "",
         "N* = 1 + 2 (per mesh ours - per mesh other) / (per pair other - per pair ours): with all the pairs of "
         f"N >= N* meshes ours costs less. Wall-clock = core-s / {cc.CORES_REF} + GPU s (16 cores + 1 GPU, like "
         "`scala_ext.csv`); summed = core-s + GPU s. `nostro_gpu` = bk32 GPU operators (data path); `nostro_gpu_bk` = "
         "E10 GPU operators (bk), only in the main measurement; `nostro` = CPU operators.", "",
         "| hardware | nostro (ours) | contro (against) | N*, wall-clock | N*, summed |", "|---|---|---|---|---|"]
    L += [f"| {r.hardware} | {r.nostro} | {r.contro} | {fn(r.N_star_a_muro)} | {fn(r.N_star_sommato)} |"
          for r in rows.itertuples()]
    L += ["", "## Isolated pair of two never-seen meshes", "",
          "2 x per mesh + per pair (ours: two encodings + one comparison). Sum = CPU + GPU in series, one core.", "",
          "| hardware | method | CPU (s) | GPU (s) | sum (s) |", "|---|---|---|---|---|"]
    L += [f"| {r.hardware} | {r.metodo} | {cc.fmt(r.cpu_s)} | {cc.fmt(r.gpu_s)} | {cc.fmt(r.somma_s)} |"
          for r in iso.itertuples()]
    (a.out / "breakeven.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("fit", "varifold", "gw", "perc", "report", "breakeven"))
    p.add_argument("--model", choices=("gnm", "flame2023"), default="gnm")
    p.add_argument("--work", type=Path, default=None)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--pool", type=int, default=4, help="fit, perc: processes of round 0 (excluded)")
    a = p.parse_args()
    os.environ.setdefault("PYTHONHASHSEED", "0")
    {"fit": fit, "varifold": varifold, "gw": gw, "perc": perc, "report": report,
     "breakeven": breakeven}[a.step](a)


if __name__ == "__main__":
    main()

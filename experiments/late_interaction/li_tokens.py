#!/usr/bin/env python3
"""Per-vertex tokens of the two factorized seeds and late-interaction distances per set of meshes (no GT).

    v3_work/unified_gt/run.sh experiments/late_interaction/li_tokens.py stage            (sets; links of the pilot meshes)
    (li.sbatch, step ops: areanorm k_eig 128 operators of the pilot meshes)
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 EXPERIMENTS_NV=--nv experiments/competitors/gw_percettivi/gp_run.sh \
        experiments/late_interaction/li_tokens.py run --seed s1234                         (li.sbatch, step run; GPU L40S)

``stage``: ``WORK/sets.json`` with, per set, meshes (subject, topology, file), folder of the operators, scale
table and (evaluated views) the embeddings of the matrix for the check; links of the pilot meshes in
``OPS_ROOT/pilot_<view>/in``. Meshes in subject-by-subject order (sorted subjects, topologies ``NOCROP``): the
meshes of the same subject are contiguous (``li_dist.chamfer_set``).

``run`` (one process per seed; GPU mandatory): sha256 of the checkpoint, then the model with the hooks of
``eval_v3.install`` and the arguments of ``d3_embed.sbatch`` (like ``experiments/cost_comparison/cc.py ours``: same loader,
same ``forward_model``, ``FORMA_V3_FACTORIZED_OUT=full``). For every mesh ONE forward without noise, with TF32 on as
in the development embeddings, and two hooks that do not change anything: a pre-hook of the model reads X (vertices in the global
frame, the input of ``EncoderV3.forward``) and a wrapper of ``model.pool`` reads Z (the per-vertex features,
``model_v3.py:92-93``) and w (the weights of the pooling, ``model_v3.py:97``) before the pooling (``model_v3.py:98``). Tokens =
(Z_i, w_i / sum w) on the vertices with w_i > 0. Subsample (``N_SUB`` vertices): farthest point sampling on X from the vertex
closest to the weighted barycentre, masses = sum of the weights of the vertices closest (in X) to each sample (Voronoi; like
``gp_gw``). Per mesh, [s, u] of the pooling, indices and masses of the subsample are saved (``meta_path``); the tokens stay
on the GPU. Distances (TF32 off, ``li_dist``): ``chamfer`` on all the pairs of different subjects
(``chamfer_set``), ``chamfer_sub`` and ``sinkhorn`` on the pairs of the set (pilot and views: different subjects;
held-out: same generator, different subjects and labels, like ``fact_calib.calib_one``). Epsilon = ``EPS_REL`` x
s0, s0 = median of the cost c on the subsamples of ``S0_PAIRS`` random pairs (``rng(0)``) of the two pilots (no GT).
Times per isolated pair on ``TIME_PAIRS`` pairs of the pilot (tie rule of the pilot). Outputs:
``dist_path`` (matrices (M, M) per variant, iterations and convergence of Sinkhorn, seconds), ``meta_path``,
``WORK/dist/<seed>/run.json`` (checks: Z against the embeddings of the matrix, Chamfer against float64, Sinkhorn against
POT, s0 and epsilon, environment).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import li_common as lc

S0_PAIRS, TIME_PAIRS, CHECK_PAIRS, POT_PAIRS = 200, 100, 4, 2
ORDER = ("pilot_hifi3d", "pilot_facescape", "heldout", "hifi3d", "facescape")


def log(msg: str) -> None:
    print(f"[li] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------------------------------ staging

def stage() -> None:
    sys.path.insert(0, str(lc.EXPERIMENTS / "baselines_mm"))
    sys.path.insert(0, str(lc.TRAINER / "tools"))
    import blmm
    import fact_paired as fp
    sets = {}
    for v in lc.VIEWS:
        ev = sorted(blmm.subjects(v))
        pil = sorted(blmm.template_subjects(v)[:lc.PILOT_SUBJECTS])
        if set(pil) & set(ev):
            raise SystemExit(f"{v}: pilot subjects among the evaluated")
        store = {s: str(fp.embeddings(lc.FP_DOM[v], m["store_variant"], "072")) for s, m in lc.SEEDS.items()}
        key = Path(store["s1234"]).parents[1] / "eval_key.txt"
        ops = Path(dict(x.split("=", 1) for x in key.read_text().split())["data_dir"])
        table = lc.SCALE_TABLES / lc.TABLE[v]
        for name, subj, d, st in ((v, ev, ops, store), (f"pilot_{v}", pil, lc.pilot_ops(v) / "ops", None)):
            items = [(s, t, blmm.mesh_path(v, s, t).name) for s in subj for t in lc.NOCROP]
            sets[name] = {"view": v, "domain": blmm.VIEWS[v]["domain"], "items": items, "ops": str(d),
                          "table": str(table), "store": st}
        src = lc.pilot_ops(v) / "in"
        src.mkdir(parents=True, exist_ok=True)
        for s in pil:
            for t in lc.NOCROP:
                p = blmm.mesh_path(v, s, t)
                if not (src / p.name).exists():
                    (src / p.name).symlink_to(p.resolve())
        log(f"{v}: {len(ev)} evaluated, pilot {pil}, development operators {ops}")
    for name, s in sets.items():
        missing = [f for _, _, f in s["items"] if not (Path(s["ops"]) / f).exists()]
        s["ops_missing"] = len(missing)
    lc.atomic_json(lc.WORK / "sets.json", {**sets, "_stamp": lc.stamp()})
    log("sets.json: " + ", ".join(f"{k} {len(s['items'])} meshes" for k, s in sets.items()))


def heldout_set() -> dict:
    """Subset of the held-out subjects of the calibration of c (``fact_calib``): ``HELDOUT_SUBJECTS`` subjects per
    generator (``rng(HELDOUT_SEED)``), all the labels; meshes per generator, then subject (contiguous blocks)."""
    p = lc.WORK / "heldout.json"
    if p.exists():
        return json.loads(p.read_text())
    sys.path.insert(0, str(lc.TRAINER / "tools"))
    import fact_calib
    from common import domain_of
    held = fact_calib.heldout_subjects()
    pick = {d: sorted(np.random.default_rng(lc.HELDOUT_SEED).choice(held[d], lc.HELDOUT_SUBJECTS, replace=False).tolist())
            for d in fact_calib.DOMS}
    names = [f"{s}_GTready_{t}.npz" for d in fact_calib.DOMS for s in pick[d] for t in sorted(lc.HELDOUT_LABELS)]
    have = {p.name for p in (lc.HELDOUT_OPS / "ops").glob("*.npz")}
    if set(names) - have:
        raise SystemExit(f"held-out: {len(set(names) - have)} meshes without operators")
    out = {"view": "heldout", "domain": "heldout", "ops": str(lc.HELDOUT_OPS / "ops"),
           "table": str(lc.HELDOUT_OPS / "scale_table.npz"), "store": None, "subjects": pick,
           "items": [(n[:-4].split("_GTready_")[0], n[:-4].split("_GTready_")[1], n) for n in names],
           "generator": {n[:-4].split("_GTready_")[0]: domain_of(n[:-4].split("_GTready_")[0]) for n in names}}
    lc.atomic_json(p, out)
    return out


def set_pairs(name: str, st: dict) -> tuple[np.ndarray, np.ndarray]:
    subj = np.asarray([s for s, _, _ in st["items"]])
    i, j = lc.pair_index(subj)
    if name == "heldout":                                       # fact_calib.calib_one: same generator, different labels
        gen = np.asarray([st["generator"][s] for s in subj])
        lab = np.asarray([t for _, t, _ in st["items"]])
        keep = (gen[i] == gen[j]) & (lab[i] != lab[j])
        i, j = i[keep], j[keep]
    return i, j


# ------------------------------------------------------------------------------------------ model

class Embedder:
    """The model of a seed with the hooks of eval_v3 (like ``cc.ours``) and the reading of X, Z, w."""

    def __init__(self, seed: str, tables: list[str]) -> None:
        import torch
        os.environ.update(FORMA_V3_FACTORIZED_OUT="full", FORMA_EVAL_SCENARIOS="clean",
                          FORMA_V3_SCALE_TABLES=":".join(tables))
        sys.path.insert(0, str(lc.TRAINER))
        sys.path.insert(0, str(lc.EXPERIMENTS / "ava256"))
        import eval_v3
        from conf_embed import ARGS                                     # the arguments of d3_embed.sbatch
        ck = lc.checkpoint(seed)
        got = lc.sha256(ck)
        if got != lc.SEEDS[seed]["sha256"]:
            raise SystemExit(f"{seed}: sha256 of the checkpoint {got}, expected {lc.SEEDS[seed]['sha256']}")
        _, cargs = eval_v3._ckpt_args(["--model_path", str(ck)])
        import robustness.model_helpers  # noqa: F401
        import robustness.data_utils  # noqa: F401
        eval_v3.install(cargs)
        pert = lc.REPO / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic" / "perturbated"
        sys.path.insert(0, str(pert))
        sys.path.insert(0, str(pert.parent))
        import compare_model_vs_chamfer_topology_breakdown as bd
        self.base = base = bd.base
        names = lc.WORK / "tmp" / f"names_{os.getpid()}.npz"
        names.parent.mkdir(parents=True, exist_ok=True)
        np.savez(names, names=np.asarray(["id000000"]), D_orig=np.zeros((1, 1)))
        sys.argv = ["li", "--model_path", str(ck), "--data_dir", str(lc.HELDOUT_OPS / "ops"), "--dist_npz", str(names),
                    *ARGS]
        cli = bd.parse_args()
        _, ckpt = base._resolve_run_dir_and_checkpoint(cli.model_path, selector=str(cli.checkpoint_selector))
        margs = base._resolve_runtime_args(cli, base.merge_run_args(ckpt, explicit_config_json=cli.config_json))
        base.seed_everything(int(margs.seed))
        self.device = base._resolve_device(cli.device)
        if self.device.type != "cuda":
            raise SystemExit("run: the GPU is needed")
        model = base.build_model(args=margs, device=self.device)
        model.load_state_dict(base.load_checkpoint_bundle(ckpt)["state_dict"], strict=True)
        model.eval()
        names.unlink()
        self.cap: dict = {}
        orig_pool = model.pool

        def pool(Z, mass, w_raw=None):                                  # FactorizedEncoderV3.pool, unchanged
            self.cap["Z"], self.cap["w"] = Z, (mass if w_raw is None else w_raw)
            return orig_pool(Z, mass, w_raw)

        def pre(_mod, args):
            self.cap["X"] = args[0]

        model.pool = pool
        model.register_forward_pre_hook(pre)
        self.model, self.torch, self.checkpoint = model, torch, ckpt

    def __call__(self, dataset, idx: int):
        """([s, u] (257,), tokens Z (n, 256) float32, weights a (n,) summing to 1, X (n, 3)) on the vertices with weight > 0."""
        torch = self.torch
        from li_dist import tf32
        self.cap.clear()
        with torch.no_grad(), tf32(True):
            sd = self.base.sample_to_device(dataset[idx], device=self.device)
            z, _ = self.base.forward_model(model=self.model, sample_dict=sd, V_in=sd["verts"], return_gate_info=False,
                                           add_noise=False)
        Z, w, X = self.cap["Z"], self.cap["w"].reshape(-1), self.cap["X"]
        keep = w > 0
        w = w[keep].double()
        return z.squeeze(0).double().cpu().numpy(), Z[keep].float(), (w / w.sum()).float(), X[keep].double()


def subsample(X, a, n: int):
    """FPS on X from the vertex closest to the weighted barycentre; Voronoi masses (sum of a on the closest sample)."""
    import torch
    c = (a.double()[:, None] * X).sum(0) / a.double().sum()
    idx = torch.empty(min(n, len(X)), dtype=torch.long, device=X.device)
    idx[0] = int(((X - c) ** 2).sum(1).argmin())
    d = ((X - X[idx[0]]) ** 2).sum(1)
    for k in range(1, len(idx)):
        idx[k] = d.argmax()
        d = torch.minimum(d, ((X - X[idx[k]]) ** 2).sum(1))
    near = torch.cdist(X, X[idx], compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
    m = torch.zeros(len(idx), dtype=torch.float64, device=X.device).index_add_(0, near, a.double())
    return idx, (m / m.sum()).float()


# ------------------------------------------------------------------------------------------ GPU step

def embed_set(E: Embedder, name: str, st: dict, seed: str) -> dict:
    """Tokens of all the meshes of the set (GPU), subsample, [s, u]; meta and check against the matrix."""
    torch = E.torch
    ds = E.base.GTReadyDataset(st["ops"])
    pos = {Path(f).name: k for k, f in enumerate(ds.files)}
    toks, ws, S, Sm, zs, nt, sidx = [], [], [], [], [], [], []
    t0 = time.time()
    for k, (_, _, fn) in enumerate(st["items"]):
        z, Z, a, X = E(ds, pos[fn])
        idx, m = subsample(X, a, lc.N_SUB)
        toks.append(Z)
        ws.append(a)
        S.append(Z[idx])
        Sm.append(m)
        zs.append(z)
        nt.append(len(Z))
        sidx.append(idx.cpu().numpy())
        if k % 100 == 0:
            log(f"{name}: mesh {k + 1}/{len(st['items'])}, {time.time() - t0:.0f}s")
    t_emb = time.time() - t0
    T = torch.cat(toks)
    mu = T.mean(0, keepdim=True)                                       # centring: c does not change
    T -= mu
    out = {"T": T, "w": torch.cat(ws), "off": np.concatenate([[0], np.cumsum(nt)]), "S": torch.stack(S) - mu,
           "m": torch.stack(Sm), "Z": np.stack(zs), "n_tokens": np.asarray(nt), "seconds_embed": t_emb}
    del toks
    lc.atomic_savez(lc.meta_path(seed, name), Z=out["Z"], n_tokens=out["n_tokens"], sub_idx=np.stack(sidx),
                    sub_mass=out["m"].cpu().numpy(), subjects=np.asarray([s for s, _, _ in st["items"]]),
                    topologies=np.asarray([t for _, t, _ in st["items"]]), files=np.asarray([f for _, _, f in st["items"]]),
                    checkpoint=str(E.checkpoint))
    if st.get("store"):                                                # [s, u] against the embeddings of the matrix (A100)
        with np.load(st["store"][seed], allow_pickle=True) as z:
            p = {(str(s), str(t)): r for r, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
            ref = np.asarray(z["Z"], np.float64)[[p[(s, t)] for s, t, _ in st["items"]]]
        out["check_Z"] = {"max_abs": float(np.abs(out["Z"] - ref).max()),
                          "max_abs_s": float(np.abs(out["Z"][:, 0] - ref[:, 0]).max()),
                          "max_rel_u": float((np.linalg.norm(out["Z"][:, 1:] - ref[:, 1:], axis=1) /
                                              np.linalg.norm(ref[:, 1:], axis=1)).max())}
    log(f"{name}: {len(nt)} meshes in {t_emb:.0f}s, tokens {int(sum(nt))} (median {int(np.median(nt))}), "
        f"Z check {out.get('check_Z')}")
    return out


def s0_of(sets_tok: dict) -> float:
    """Median of the cost c on the subsamples of ``S0_PAIRS`` random pairs of the two pilots (no GT)."""
    import li_dist as ld
    vals = []
    for name in ("pilot_hifi3d", "pilot_facescape"):
        st, tk = sets_tok[name]
        i, j = set_pairs(name, st)
        sel = np.random.default_rng(0).choice(len(i), S0_PAIRS // 2, replace=False)
        for q in sel:
            C = ld.cost_batch(tk["S"][[i[q]]], tk["S"][[j[q]]])
            vals.append(C.flatten().cpu().numpy())
    return float(np.median(np.concatenate(vals)))


def dist_set(name: str, st: dict, tk: dict, eps: float, seed: str) -> dict:
    import li_dist as ld
    torch = __import__("torch")
    subj = np.asarray([s for s, _, _ in st["items"]])
    M = len(subj)
    i, j = set_pairs(name, st)
    t0 = time.time()
    torch.cuda.synchronize()
    stop = None
    if name == "heldout":                                       # only within the generator (meshes sorted by generator)
        gen = np.asarray([st["generator"][s] for s in subj])
        if any(gen[k] in gen[:k] and gen[k - 1] != gen[k] for k in range(1, M)):
            raise SystemExit("held-out: generators not contiguous in the order of the meshes")
        stop = np.asarray([np.flatnonzero(gen == g).max() + 1 for g in gen])
    Dc = ld.chamfer_set(tk["T"], tk["w"], tk["off"], subj, stop=stop, log=lambda m: log(f"{name}: {m}"))
    torch.cuda.synchronize()
    t_ch = time.time() - t0
    r = ld.sub_pairs(tk["S"], tk["m"], i, j, eps, log=lambda m: log(f"{name}: {m}"))
    D = {"chamfer": Dc}
    for v in ("chamfer_sub", "sinkhorn"):
        D[v] = np.full((M, M), np.nan)
        np.fill_diagonal(D[v], 0.0)
        D[v][i, j] = D[v][j, i] = r[v]
    keep = np.zeros((M, M), bool)
    keep[i, j] = keep[j, i] = True
    D["chamfer"] = np.where(keep | np.eye(M, dtype=bool), D["chamfer"], np.nan)
    sec = {"chamfer": t_ch, **r["seconds"]}
    lc.atomic_savez(lc.dist_path(seed, name), subjects=subj, topologies=np.asarray([t for _, t, _ in st["items"]]),
                    pair_i=i, pair_j=j, sk_iter=r["sk_iter"], sk_err=r["sk_err"], eps=eps,
                    **{f"D_{v}": D[v] for v in lc.VARIANTS})
    info = {"meshes": M, "pairs": int(len(i)), "seconds": sec, "s_per_pair_batched": {v: s / len(i) for v, s in sec.items()},
            "sinkhorn_not_converged": int((np.abs(r["sk_iter"]) >= lc.SK_MAX_ITER).sum()),
            "sinkhorn_log_fallback": int((r["sk_iter"] < 0).sum()),
            "sinkhorn_iter_median": float(np.median(np.abs(r["sk_iter"]))),
            "sinkhorn_iter_max": int(np.abs(r["sk_iter"]).max()),
            "nan": {v: int(np.isnan(D[v][i, j]).sum()) for v in lc.VARIANTS}}
    log(f"{name}: distances {info}")
    return info


def checks(name: str, st: dict, tk: dict, eps: float, seed: str) -> dict:
    """Chamfer of ``chamfer_set`` against float64 on CPU and against ``chamfer_pair``; block Sinkhorn against POT."""
    import li_dist as ld
    with np.load(lc.dist_path(seed, name)) as z:
        i, j, Dc, Ds = z["pair_i"], z["pair_j"], z["D_chamfer"], z["D_sinkhorn"]
    rng = np.random.default_rng(1)
    q = rng.choice(len(i), CHECK_PAIRS, replace=False)
    off, T, w = tk["off"], tk["T"], tk["w"]
    ch = []
    for a_, b_ in zip(i[q], j[q]):
        X, Y = T[off[a_]:off[a_ + 1]], T[off[b_]:off[b_ + 1]]
        ref = ld.chamfer_f64(X.double().cpu().numpy(), w[off[a_]:off[a_ + 1]].double().cpu().numpy(),
                             Y.double().cpu().numpy(), w[off[b_]:off[b_ + 1]].double().cpu().numpy())
        pair = ld.chamfer_pair(X, w[off[a_]:off[a_ + 1]], Y, w[off[b_]:off[b_ + 1]])
        ch.append((abs(Dc[a_, b_] - ref) / ref, abs(pair - Dc[a_, b_]) / ref))
    pot = []                                                     # POT in float64 on CPU is slow: only on the pilots
    q2 = rng.choice(len(i), POT_PAIRS if name.startswith("pilot_") else 0, replace=False)
    for a_, b_ in zip(i[q2], j[q2]):
        C = ld.cost_batch(tk["S"][[a_]], tk["S"][[b_]])[0].double().cpu().numpy()
        ref = ld.check_pot(C, tk["m"][a_].double().cpu().numpy(), tk["m"][b_].double().cpu().numpy(), eps)
        pot.append(abs(Ds[a_, b_] - ref) / ref)
    return {"chamfer_vs_float64_rel_max": float(max(c[0] for c in ch)),
            "chamfer_pair_vs_set_rel_max": float(max(c[1] for c in ch)), "n_chamfer": len(ch),
            "sinkhorn_vs_pot_rel_max": float(max(pot)) if pot else None, "n_pot": len(pot)}


def timing(name: str, st: dict, tk: dict, eps: float) -> dict:
    """Seconds per ISOLATED pair (one at a time, ``torch.cuda.synchronize``) on ``TIME_PAIRS`` pairs of the pilot:
    median per variant (tie rule of the pilot); the warm-up (the first 3 pairs) is excluded."""
    import li_dist as ld
    torch = __import__("torch")
    i, j = set_pairs(name, st)
    q = np.random.default_rng(2).choice(len(i), TIME_PAIRS + 3, replace=False)
    off, T, w, S, m = tk["off"], tk["T"], tk["w"], tk["S"], tk["m"]
    t = {v: [] for v in lc.VARIANTS}
    for a_, b_ in zip(i[q], j[q]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ld.chamfer_pair(T[off[a_]:off[a_ + 1]], w[off[a_]:off[a_ + 1]], T[off[b_]:off[b_ + 1]], w[off[b_]:off[b_ + 1]])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        C = ld.cost_batch(S[[a_]], S[[b_]])
        ld.chamfer_batch(C, m[[a_]], m[[b_]]).cpu()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        C = ld.cost_batch(S[[a_]], S[[b_]])
        ld.sinkhorn_batch(C, m[[a_]], m[[b_]], eps)[0].cpu()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        for v, s in zip(lc.VARIANTS, (t1 - t0, t2 - t1, t3 - t2)):
            t[v].append(s)
    return {v: {"median_s": float(np.median(x[3:])), "p25_s": float(np.percentile(x[3:], 25)),
                "p75_s": float(np.percentile(x[3:], 75)), "n": len(x) - 3} for v, x in t.items()}


def run(seed: str, only: list[str]) -> None:
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0":
        raise SystemExit("run: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 is needed (TF32 is turned on only in the forward)")
    sets = lc.load_sets()
    sets["heldout"] = heldout_set()
    tables = sorted({sets[n]["table"] for n in ORDER})
    E = Embedder(seed, tables)
    import li_dist as ld
    torch = E.torch
    rep_p = lc.WORK / "dist" / seed / "run.json"
    rep = json.loads(rep_p.read_text()) if rep_p.exists() else {}
    rep.update(tf32_check_rel=ld.check_no_tf32(E.device), gpu=torch.cuda.get_device_name(0),
               checkpoint=str(E.checkpoint.relative_to(lc.REPO)), sha256=lc.SEEDS[seed]["sha256"], n_sub=lc.N_SUB,
               eps_rel=lc.EPS_REL, sk_tol=lc.SK_TOL, sk_max_iter=lc.SK_MAX_ITER, **lc.stamp())
    tok = {}
    for name in ("pilot_hifi3d", "pilot_facescape"):                  # s0 from the pilots, before any distance
        tok[name] = (sets[name], embed_set(E, name, sets[name], seed))
    rep["s0"] = s0_of(tok)
    eps = lc.EPS_REL * rep["s0"]
    rep["eps"] = eps
    log(f"s0 {rep['s0']:.5g}, epsilon {eps:.5g}")
    for name in ORDER:
        if only and name not in only:
            continue
        st = sets[name]
        tk = tok.pop(name)[1] if name in tok else embed_set(E, name, st, seed)
        info = dist_set(name, st, tk, eps, seed)
        info["embed_seconds"] = tk["seconds_embed"]
        info["check_Z_vs_matrice"] = tk.get("check_Z")
        info["checks"] = checks(name, st, tk, eps, seed)
        if name.startswith("pilot_"):
            info["timing_isolated"] = timing(name, st, tk, eps)
        rep.setdefault("sets", {})[name] = info
        lc.atomic_json(rep_p, rep)
        del tk
        torch.cuda.empty_cache()
    log(f"done: {rep_p}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("stage", "run"))
    p.add_argument("--seed", choices=list(lc.SEEDS))
    p.add_argument("--only", default="", help="run: only these sets (commas; the pilots are always embedded for s0)")
    a = p.parse_args()
    if a.step == "stage":
        stage()
    else:
        run(a.seed, [x for x in a.only.split(",") if x])


if __name__ == "__main__":
    main()

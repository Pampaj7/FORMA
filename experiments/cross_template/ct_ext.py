#!/usr/bin/env python3
"""Cross-template benchmark, additional methods (POST HOC, DESCRIPTIVE, 27/10/2026): GNM fit vB (size + shape),
ULRSSM via template, varifold in mm, LPIPS on depth renders (FR), estimated size; Delta and rho_rank as in the
benchmark (``ct_eval``, ``rs.py xtemplate``), plus the Delta of metrical NoW (already computed, ``ct_pairs``).

    experiments/outlineB/run_o3d.sh experiments/cross_template/ct_ext.py est_cs --source hifi3d --workers 64              (CPU)
    experiments/outlineB/run_o3d.sh experiments/cross_template/ct_ext.py gnm --source hifi3d --workers 64                 (CPU)
    experiments/outlineB/run_o3d.sh experiments/cross_template/ct_ext.py varifold --source hifi3d --shard 0/2             (GPU)
    experiments/competitors/gw_percettivi/gp_run.sh experiments/cross_template/ct_ext.py lpips --source hifi3d --workers 32 (CPU)
    experiments/run.sh experiments/cross_template/ct_ext.py ulrssm --source hifi3d --cache /tmp/<job> --workers 16       (GPU)
    v3_work/unified_gt/run.sh experiments/cross_template/ct_ext.py eval --workers 16                    (READS THE GTs)
    (ct_ext.sbatch)

Meshes: the 1,000 of the ``common`` variant of every source (all those of ``ct_transfer``; the E4c exclusions are
applied by ``eval``), already in mm in the GT-F frame (ct_common): ``blmm.to_mm`` becomes the identity (``mm_frame``), the rest
of the pipelines is imported unchanged, with the configurations of the development benchmark (no tuning):
  * ``est_cs``: robust centroid size ``blmm.mesh_scalars``, distance ``blmm_eval.log_abs`` (fm_eval ``est_cs``);
  * ``gnm``: ``bp_e2.fit_items`` (NICP, A, B frozen ``bp.LOOP``; region of ``fit.npz`` of the source view, like
    the crop of ``bp_e2``; seed ``blmm.mesh_seed(subject, template)``, like ``ct_pairs`` for the NICP), distance
    ``bp.composition`` with k of ``bp_paired_e2.k_values`` (fm_eval ``gnm_vb_comp``);
  * ``varifold``: ``bp.varifold_measure`` and ``geometric_kernel.inner_products`` (like ``bp_varifold.py``), distance
    ``bp_paired.varifold_distances``;
  * ``lpips``: ``depth`` renders in mm at the 3 views with the camera of the domain (``gp_percettivi.render``, ``camera``),
    LPIPS from the Grams (``lpips_matrix``, check ``lpips_check``), mean over the views (plug-in ``lpips/depth|fr``);
  * ``ulrssm``: checkpoint of ``selection.json`` (faces_xyz), GNM template -> mesh map like variant (b) of
    ``ulr_eval.run``, distance ``ulr_eval.tpl_distances`` FR (plug-in ``ulrssm/faces_xyz|tpl_fr``).
Per-mesh outputs (outside git) in ``datasets/CROSS_TEMPLATE/pairs_ext/<source>_common_<method>.npz`` with ``names`` and
``hash`` (sha1 of the meshes, checked by ``eval``).

``eval``, per source: meshes, E4c exclusions and rows of ``ct_eval.evaluate`` (common variant: pairs with all the
readings of the benchmark finite); Delta = weighted Spearman with FR (``ct_eval.spearman_reps``, same replicates) on
``cross_unseen:compact_s1234`` - ``same_transfer_unseen:compact_s1234`` (the ICP and NICP pairs in the table), on the
rows where the method is also finite, paired 95% CI; rho_rank = stability Spearman of ``rs.method_values`` (all
the ordered pairs of templates, other identities in the native template) median over the identities with CI of
``rs.boot_median``. Check: ICP and NICP on template recomputed against ``deltas.csv`` and ``summary_xtemplate.csv``.
Outputs in ``experiments/runs/evidence/xtemplate_ext/``: ``summary.csv`` (metodo, dominio, metrica, valore, lo, hi, n: rows
of the cross for delta, identities for rho_rank), ``controls.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import ct_common as K

for _p in ("experiments/baselines_param", "experiments/baselines", "experiments/competitors/gw_percettivi", "experiments/competitors/ulrssm",
           "experiments/rank_stability"):
    if str(K.REPO / _p) not in sys.path:
        sys.path.append(str(K.REPO / _p))

import blmm  # noqa: E402

EXT = K.DATA / "pairs_ext"
OUT = K.REPO / "experiments/runs/evidence/xtemplate_ext"
VARIANT = "common"
MODEL = "compact_s1234"                   # pairs of the table: connectivities not seen by FORMA-Compact s1
# method -> column of the main table (cd_eval.TABLE)
COLUMN = {"gnm": "gnm_vb_comp", "ulrssm": "plugin:ulrssm/faces_xyz|tpl_fr", "varifold": "varifold",
          "lpips": "plugin:lpips/depth|fr", "est_cs": "est_cs", "now": "now"}
_C: dict = {}


def mm_frame() -> None:
    """The meshes of the benchmark are already in mm in the GT-F frame (``ct_common``): ``blmm.to_mm`` (used by
    ``work_coords``, ``bp.varifold_measure``, ``gp_common`` and ``ulr_common``) becomes the identity."""
    blmm.to_mm = lambda view, V, name=None: np.asarray(V, dtype=np.float64)


def items(source: str) -> list[tuple[str, str, object]]:
    """(subject, template, path) of the meshes of the variant, sorted by name like ``ct_pairs.meshes``."""
    names = sorted(p.stem for p in K.mesh_dir(source, VARIANT).glob("*.npz"))
    return [(*n.split("__"), K.mesh_dir(source, VARIANT) / f"{n}.npz") for n in names]


def save(source: str, method: str, its: list, **arrays) -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    blmm.atomic_savez(EXT / f"{source}_{VARIANT}_{method}.npz", names=np.asarray([f"{s}__{t}" for s, t, _ in its]),
                      hash=np.asarray([K.mesh_hash(p) for _, _, p in its]), job=os.environ.get("SLURM_JOB_ID", "none"),
                      **arrays)


def view_of(source: str) -> str:
    return K.SOURCES[source][0]


# ---------------------------------------------------------------------------------------------- computation

def _cs(path) -> float:
    V, F = blmm.load_raw(path)
    return float(blmm.mesh_scalars(V, F)["cs"])


def est_cs(source: str, workers: int) -> None:
    its = items(source)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        cs = np.asarray(pool.map(_cs, [p for _, _, p in its], chunksize=4))
    save(source, "est_cs", its, cs=cs, seconds=time.time() - t0)
    print(f"[ct-ext] est_cs {source}: {len(its)} meshes, median cs {np.median(cs):.2f} mm, {time.time() - t0:.0f}s",
          flush=True)


def gnm(source: str, workers: int) -> None:
    import bp
    import bp_e2
    import ct_pairs
    its = items(source)
    view, prm = view_of(source), blmm.params()
    X, _ = blmm.work_coords(view, "mm", its[0][2], prm)               # check of the frame: = ct_pairs.work
    assert np.allclose(X, ct_pairs.work(K.load_mesh(its[0][2])[0], ct_pairs.unit(source))[0])
    ctx = bp_e2.fitted_context(view, "gnm", prm)
    t0 = time.time()
    arr = bp_e2.fit_items(view, "gnm", its, ctx, prm, bp.LOOP["gnm"], view not in bp.NEUTRAL_VIEWS, workers)
    save(source, "gnm", its, **{k: v for k, v in arr.items() if k not in ("subjects", "topologies")})
    bp_e2.summary("ct_ext", view, "gnm", arr, t0)


def varifold(source: str, shard: str, device: str) -> None:
    import bp
    import geometric_kernel as gk
    from geometric_matrix import to_device
    k, nsh = (int(x) for x in shard.split("/"))
    its = items(source)
    t0 = time.time()
    view = view_of(source)
    cpu = [bp.varifold_measure(view, p) for _, _, p in its]
    M = [to_device(m, device) for m in cpu]
    sig, n = bp.VARIFOLD_SIGMAS_MM, len(M)
    print(f"[ct-ext] varifold {source}: {n} measures in {time.time() - t0:.0f}s, median atoms "
          f"{int(np.median([len(m['areas']) for m in cpu]))}, device {device}", flush=True)
    G = np.full((len(sig), n, n), np.nan)
    rows = [i for i in range(n) if i % nsh == k]
    t1 = time.time()
    for r, i in enumerate(rows):
        for j in range(i, n):
            G[:, i, j] = G[:, j, i] = gk.inner_products(M[i], M[j], sig, kinds=("varifold",),
                                                        block=8192)["varifold"].cpu().numpy()
        if r % 50 == 0:
            print(f"[ct-ext] varifold {source} row {r + 1}/{len(rows)}, {time.time() - t1:.0f}s", flush=True)
    save(source, f"varifold_{k}of{nsh}", its, G=G, rows=np.asarray(rows), sigmas_mm=np.asarray(sig),
         seconds=time.time() - t1)
    print(f"[ct-ext] varifold {source} part {shard}: {len(rows)} rows in {time.time() - t1:.0f}s", flush=True)


def _render(path):
    import gp_common as gc
    import gp_percettivi as gpp
    V, F, _ = gc.mm_mesh(_C["view"], path)
    return np.stack([gpp.render(V, F, yaw, _C["H"], "depth")[0] for yaw in gpp.YAWS])


def lpips(source: str, workers: int) -> None:
    import gp_common as gc
    import gp_percettivi as gpp
    import torch
    its = items(source)
    v = gc.view(view_of(source))
    _C.update(view=v, H=gpp.camera(v))
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        img = np.stack(pool.map(_render, [p for _, _, p in its], chunksize=1))      # (n, 3 views, S, S)
    t_r = time.time() - t0
    torch.set_num_threads(1)        # with 32 threads torch segfaults on 1,000 images (job <job>); 1 thread holds
    model = gpp.lpips_model("cpu")
    per, check = [], {}
    for y, yaw in enumerate(gpp.YAWS):
        M = gpp.lpips_matrix(model, img[:, y], "cpu")
        check[f"{yaw:+.0f}"] = gpp.lpips_check(model, img[:, y], M, "cpu")
        per.append(M)
    D = np.mean(per, axis=0)
    np.fill_diagonal(D, 0.0)
    save(source, "lpips", its, D=D, check_gram_vs_forward_max_abs=json.dumps(check), camera_half_mm=_C["H"],
         render_wall_s=t_r, seconds=time.time() - t0)
    print(f"[ct-ext] lpips {source}: {len(its)} meshes, render {t_r:.0f}s, total {time.time() - t0:.0f}s, "
          f"Gram-forward check {max(check.values()):.2e}", flush=True)


def ulrssm(source: str, cache: str, workers: int) -> None:
    import torch
    import ulr_common as U
    import ulr_eval as ule
    its = items(source)
    v = U.view(view_of(source))
    v["items"] = its
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    ok, failed = ule.prepare(v, cache, workers)
    print(f"[ct-ext] ulrssm {source}: {len(ok)} meshes prepared in {time.time() - t0:.0f}s, failed {len(failed)} "
          f"{list(failed.values())[:3]}", flush=True)
    sel = json.loads((U.OUT / "selection.json").read_text())
    device = torch.device("cuda")
    net, input_type = U.load_net(K.REPO / sel["ckpt"], device, cache)
    T = U.template_gnm()                                    # variant (b) of ulr_eval.run, mesh by mesh
    rT = U.prep(T["V"], T["F"], cache)
    GT = ule.on_gpu(net, {**rT, "Vmm": T["V"].astype(np.float32), "w": np.ones(len(T["V"]), np.float32), "cs": 1.0},
                    cache, 1.0, device)
    Ut = np.full((len(its), T["n_unified"], 3), np.nan)
    for k, r in ok.items():
        g = ule.on_gpu(net, r, cache, v["cs_ref"], device)
        idx = U.p2p(g["f"], GT["f"], g["e"], GT["e"], GT["m"])
        Ut[k] = np.einsum("nkd,nk->nd", g["V"][idx].double().cpu().numpy()[T["pos"]], T["bary"])
    save(source, "ulrssm", its, U_tpl=Ut, ckpt=sel["ckpt"], input_type=input_type,
         failed=np.asarray([f"{k}|{e}" for k, e in failed.items()], dtype="U300"), seconds=time.time() - t0)
    print(f"[ct-ext] ulrssm {source}: {len(ok)} meshes mapped, {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ eval

def load_ext(source: str, method: str, names: list) -> dict:
    """Arrays of the file of a method, rows in the order of ``names``; sha1 of the meshes checked."""
    with np.load(EXT / f"{source}_{VARIANT}_{method}.npz", allow_pickle=False) as z:
        pos = {str(s): k for k, s in enumerate(z["names"])}
        ii = np.asarray([pos[n] for n in names])
        hashes = [str(h) for h in z["hash"]]
        if any(hashes[k] != K.mesh_hash(K.mesh_dir(source, VARIANT) / f"{n}.npz") for n, k in zip(names, ii)):
            raise SystemExit(f"{source} {method}: changed meshes (sha1)")
        return {"ii": ii, **{k: np.asarray(z[k]) for k in z.files}}


def ext_readings(source: str, names: list) -> tuple[dict, dict]:
    """({column: D (n, n)} on the order of ``names``, checks) with the distances of the imported pipelines."""
    import bp
    import bp_paired as bpp
    import bp_paired_e2 as bpe2
    import ulr_eval as ule
    D, ctrl = {}, {}
    z = load_ext(source, "est_cs", names)
    D[COLUMN["est_cs"]] = bpp.be.log_abs(z["cs"][z["ii"]])
    z = load_ext(source, "gnm", names)
    ctx = bpe2.fit_context(view_of(source), "gnm")
    beta = z["vb_beta"][z["ii"]]
    D[COLUMN["gnm"]] = bp.composition(bp.identity_sizes(beta, ctx), bp.mesh_distances(beta, ctx)["sr"], ctx,
                                      bpe2.k_values()["gnm"])
    ctrl["gnm"] = {"failed_va": [str(x) for x in z["failed_va"]], "failed_vb": [str(x) for x in z["failed_vb"]],
                   "s_per_mesh_median": float(np.nanmedian(z["t_stage"].sum(1)))}
    parts = sorted(EXT.glob(f"{source}_{VARIANT}_varifold_*of*.npz"))
    G = None
    for p in parts:
        y = load_ext(source, p.stem.split(f"{VARIANT}_", 1)[1], names)
        g = y["G"][:, y["ii"]][:, :, y["ii"]]
        G = g if G is None else np.where(np.isfinite(G), G, g)
    if G is None or not np.isfinite(G).all():
        raise SystemExit(f"{source}: incomplete varifold ({[p.name for p in parts]})")
    D[COLUMN["varifold"]] = bpp.varifold_distances(G)
    z = load_ext(source, "lpips", names)
    D[COLUMN["lpips"]] = z["D"][np.ix_(z["ii"], z["ii"])]
    ctrl["lpips_check_gram_vs_forward"] = json.loads(str(z["check_gram_vs_forward_max_abs"]))
    z = load_ext(source, "ulrssm", names)
    FR, _, diag = ule.tpl_distances(z["U_tpl"][z["ii"]])
    D[COLUMN["ulrssm"]] = FR
    ctrl["ulrssm"] = {"template": diag, "failed": [str(x) for x in z["failed"]], "ckpt": str(z["ckpt"])}
    ctrl["nan_meshes"] = {m: int((~np.isfinite(M).all(1)).sum()) for m, M in D.items()}
    return D, ctrl


def evaluate(source: str, workers: int) -> tuple[list, dict]:
    import ct_eval as E
    import rs
    names, minfo = E.mesh_list(source, VARIANT, True)
    R, _ = E.readings(source, VARIANT, names)
    new, ctrl = ext_readings(source, names)
    # rows of ct_eval.evaluate: unordered pairs with all the readings of the benchmark finite (NoW apart)
    sid = np.asarray([n.split("__")[0] for n in names])
    tpl = np.asarray([n.split("__")[1] for n in names])
    subj = sorted(set(sid))
    si = np.asarray([subj.index(s) for s in sid])
    gt = E.load_gt(K.SOURCES[source][2], subj)
    nat = K.SOURCES[source][1]
    ia, ib = np.triu_indices(len(names), 1)
    fin = np.all([np.isfinite(R[m][ia, ib]) for m in R if m != "now"], axis=0)
    ia, ib = ia[fin], ib[fin]
    sa, sb, ta, tb = si[ia], si[ib], tpl[ia], tpl[ib]
    G = {g: gt[g][sa, sb] for g in ("fr", "sr")}
    ua = np.asarray([E.unseen(MODEL, t) for t in ta])
    ub = np.asarray([E.unseen(MODEL, t) for t in tb])
    diff = (sa != sb) & ua & ub
    cross, same = diff & (ta != tb), diff & (ta == tb) & (ta != nat)
    cnt = E.counts(len(subj), K.SOURCES[source][3])
    cols = {"icp": R["icp"], "nicp_template": R["nicp_template"], "now": R["now"], **new}
    rows, check = [], {}
    # rho_rank (rs.xtemplate, ref_fixed, all the template pairs)
    keys = [tuple(n.split("__")) for n in names]
    pos = {k: i for i, k in enumerate(keys)}
    tpls = sorted(set(tpl))
    pairs = [(a, b) for a in tpls for b in tpls if a != b]
    cnt_rs = rs.counts(len(subj))
    for m, M in cols.items():
        x = M[ia, ib]
        ok = np.isfinite(x)
        V = E.spearman_reps([x], G, sa, sb, cnt, [np.flatnonzero(cross & ok), np.flatnonzero(same & ok)], workers)
        d = V[:, 0, 0, 0] - V[:, 1, 0, 0]                    # FR
        lo, hi = E.ci(d)
        rows.append({"metodo": m, "dominio": source, "metrica": "delta", "valore": d[0], "lo": lo, "hi": hi,
                     "n": int((cross & ok).sum())})
        check[m] = {"rows_cross": int((cross & ok).sum()), "rows_same": int((same & ok).sum()),
                    "rows_cross_benchmark": int(cross.sum()), "rows_same_benchmark": int(same.sum()),
                    "rho_cross": float(V[0, 0, 0, 0]), "rho_same": float(V[0, 1, 0, 0])}
        if m == "now":                                       # rho_rank of NoW already exists (summary_xtemplate.csv)
            continue
        X = rs.method_values(M, pos, subj, tpls, pairs, "ref_fixed", nat)
        med, lo, hi, n = rs.boot_median(X[:, 0], cnt_rs)
        rows.append({"metodo": m, "dominio": source, "metrica": "rho_rank", "valore": med, "lo": lo, "hi": hi, "n": n})
    return rows, {"meshes": minfo, "rows_main": int(len(ia)), "sets": check, **ctrl}


def reproduction(rows: list) -> dict:
    """ICP and NICP on template recomputed here against the outputs of the benchmark (deltas.csv, summary_xtemplate.csv)."""
    import pandas as pd
    d = pd.read_csv(K.OUT / "deltas.csv")
    d = d[(d["variant"] == VARIANT) & d["exclusions"] & (d["gt"] == "fr") & (d["set"] == f"cross_unseen:{MODEL}")
          & (d["vs"] == f"same_transfer_unseen:{MODEL}")]
    s = pd.read_csv(K.REPO / "experiments/runs/evidence/rank_stability/summary_xtemplate.csv")
    s = s[(s["sottoinsieme"] == "tutte") & (s["riferimento"] == "ref_fixed") & (s["metrica"] == "spearman")]
    out = {}
    for r in rows:
        if r["metodo"] not in ("icp", "nicp_template"):
            continue
        if r["metrica"] == "delta":
            ref = d[(d["source"] == r["dominio"]) & (d["method"] == r["metodo"])].iloc[0]
            got, exp = (r["valore"], r["lo"], r["hi"]), (ref["delta"], ref["lo"], ref["hi"])
        else:
            ref = s[(s["dominio"] == f"{r['dominio']}/{VARIANT}") & (s["metodo"] == r["metodo"])].iloc[0]
            got, exp = (r["valore"], r["lo"], r["hi"]), (ref["mediana"], ref["lo"], ref["hi"])
        out[f"{r['dominio']}|{r['metodo']}|{r['metrica']}"] = {
            "qui": [float(x) for x in got], "benchmark": [float(x) for x in exp],
            "max_abs": float(np.max(np.abs(np.subtract(got, exp))))}
    return out


def run_eval(workers: int) -> None:
    import pandas as pd
    rows, ctrl = [], {}
    for source in K.SOURCES:
        t0 = time.time()
        r, c = evaluate(source, workers)
        rows += r
        ctrl[source] = {**c, "seconds": time.time() - t0}
        print(f"[ct-ext] eval {source}: {time.time() - t0:.0f}s", flush=True)
    rep = reproduction(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out = df[~df["metodo"].isin(["icp", "nicp_template"])]
    assert set(out["metodo"]) == set(COLUMN.values()) and not out.duplicated(["metodo", "dominio", "metrica"]).any()
    out.to_csv(OUT / "summary.csv", index=False)
    K.save_json(OUT / "controls.json", {"reproduction": rep, "per_source": ctrl, "column_of_method": COLUMN,
                                        "job": os.environ.get("SLURM_JOB_ID", "none"),
                                        "date": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(df.to_string(), flush=True)
    print(f"[ct-ext] reproduction: max deviation {max(v['max_abs'] for v in rep.values()):.2e} "
          f"{json.dumps({k: v['max_abs'] for k, v in rep.items()})}", flush=True)


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("est_cs", "gnm", "varifold", "lpips", "ulrssm", "eval"))
    p.add_argument("--source", default="hifi3d")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache", default="")
    a = p.parse_args()
    mm_frame()
    if a.step == "eval":
        run_eval(a.workers)
        return
    for s in a.source.split(","):
        {"est_cs": lambda: est_cs(s, a.workers), "gnm": lambda: gnm(s, a.workers),
         "varifold": lambda: varifold(s, a.shard, a.device), "lpips": lambda: lpips(s, a.workers),
         "ulrssm": lambda: ulrssm(s, a.cache, a.workers)}[a.step]()


if __name__ == "__main__":
    main()

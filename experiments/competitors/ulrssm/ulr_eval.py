#!/usr/bin/env python3
"""ULRSSM distances on the evaluation views: per pair (variant a) and per mesh via template (variant b).

    experiments/run.sh experiments/competitors/ulrssm/ulr_eval.py smoke --ckpt <pth> --cache /tmp/<job>/ulr          (GPU, checks)
    experiments/run.sh experiments/competitors/ulrssm/ulr_eval.py run --view hifi3d --ckpt <pth> --tag faces_xyz \
        --cache /tmp/<job>/ulr --workers 32 [--shard 0/1] [--spec <json>]                             (GPU)
    v3_work/unified_gt/run.sh experiments/competitors/ulrssm/ulr_eval.py merge --view hifi3d --tag faces_xyz  (CPU)
    experiments/run.sh experiments/competitors/ulrssm/ulr_eval.py select                                              (CPU)
    (ulr.sbatch, steps smoke, eval, merge, select)

``run``: the meshes of the view (``ulr_common.view``: 100 subjects x 6 topologies with the crop, FaMoS the 15 scans, or a
``--spec``) prepared as in training (``ulr_common.prep``: oriented faces, area 1, operators in the cache of the job),
DiffusionNet features of the checkpoint, then
  (a) per pair, on the pairs ``ulr_common.pairs`` of the part ``--shard k/n``: ``ulr_common.pair_rms`` (map in both
      directions, weighted rigid alignment without scale, area-weighted RMS in mm; SR with every mesh x CS_ref / CS_i);
  (b) per mesh (part 0 only): map template -> mesh (``p2p`` with y = template: one vertex of the mesh for every
      vertex of the template) from the fixed template ``ulr_common.template_gnm`` (mean of GNM, training generator), the
      vertices of the mesh in mm carried onto the 1478 points of the unified region with the barycentric map of the template.
Output ``<tag>/parts/<view>_<k>of<n>.npz`` (outside git): distances of the pairs of the part, transferred configurations,
times per mesh and per pair.

``merge``: merges the parts; variant (b) with the functions of the evaluation GT imported and NOT modified
(``train_fr_sr.factor``, ``v3_work/canonical_gt/train_fr_sr.py``, which uses ``cgt.Canon``): a_i = ``rigid_robust``
(Tukey IRLS towards mu, one rigid alignment per mesh), z_i = (a_i - c_i) / S_i (size removed: weighted centroid and centroid size
of the mesh); FR = area-weighted RMS between the a (mm), SR = the same between the z (d_P, dimensionless), with the formula of
``train_fr_sr.save_eval`` (``cgt._euclid``). The domain passed to ``factor`` is ``famos``, for which ``Canon.to_F`` is
the identity: the transferred points are already in mm in the canonical frame. Check (``gt_check``, in every ``<view>.json``):
the same function on the native points of the 15 FaMoS TEST persons gives back ``famos_test_{fr,sr}.npz``. Outputs in
``experiments/runs/evidence/competitors_new/ulrssm/<tag>/``: ``<view>.npz`` (``subjects``, ``topologies``, ``paths``, symmetric
matrices ``D_pair_fr``, ``D_pair_sr``, ``D_tpl_fr``, ``D_tpl_sr``, NaN where not computed, configurations
``U_tpl``), ``pairs_<view>.csv`` (the pairs computed by the parts, outside git), ``fm_plugin.json`` (marking and
readings for ``experiments/full_matrix/fm_eval.py``: only the variant of ``select`` declared) and
``<view>.json`` (times, checks, failed meshes).

``smoke``: (1) the blockwise map of ``ulr_common.p2p`` against the ULRSSM path (``FMNetModel.validate_single``:
``compute_permutation_matrix`` + ``fmap2pointmap`` with ``torch.cdist``) on small HIFI3D pairs: share of vertices
with the same image; (2) times of preparation, features, map for one pair of every view (also up60k).

``select`` (rule fixed BEFORE seeing the evaluation views): between ``faces_xyz`` and ``faces_wks`` the final
checkpoint with the lower mean validation error (``train.json``, validation identities of the generators) is the
main one; the other stays as a declared variant. Output ``selection.json``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import ulr_common as U  # noqa: E402

import blmm  # noqa: E402

_P: dict = {}


# ------------------------------------------------------------------------------------------- preparation

def _prep(k: int):
    """Mesh k of the view: (k, dict with verts, faces, V mm, areas mm^2, CS, ...) or (k, error)."""
    import torch
    torch.set_num_threads(1)                         # Pool worker: no nested threads
    v = _P["view"]
    s, t, path = v["items"][k]
    try:
        V, F = blmm.load_raw(path)
        V, F = U.referenced(V, F)
        Vmm = U.to_mm(v, V, path)
        r = U.prep(Vmm, F, _P["cache"])
        cs, src = U.size_of(v, path, Vmm, F)
        return k, {"verts": r["verts"], "faces": r["faces"], "Vmm": Vmm.astype(np.float32),
                   "w": blmm.vertex_areas(Vmm, F).astype(np.float32), "cs": cs, "cs_src": src, "flipped": r["flipped"],
                   "prep_s": r["seconds"], "n": int(len(V))}
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN in all its pairs, counted)
        return k, f"{type(exc).__name__}: {exc}"


def prepare(v: dict, cache: str, workers: int) -> tuple[dict, dict]:
    _P.update(view=v, cache=cache)
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_prep, range(len(v["items"])), chunksize=1)
    ok = {k: r for k, r in res if isinstance(r, dict)}
    failed = {k: r for k, r in res if not isinstance(r, dict)}
    return ok, failed


def on_gpu(net, it: dict, cache: str, cs_ref: float, device) -> dict:
    """Features (fp16: the FaceVerse view has 18.7 M vertices), eigenvectors, mass, mm, areas, SR scale on the GPU."""
    import torch
    get = U.ulrssm()["get_operators"]
    v, f = torch.from_numpy(it["verts"]), torch.from_numpy(it["faces"]).long()
    _, mass, _, _, evecs, _, _ = get(v, f, k=U.K_FMAP, cache_dir=cache)
    t0 = time.perf_counter()
    fe = U.features(net, it["verts"], it["faces"], device)
    torch.cuda.synchronize()
    return {"f": fe.half(), "e": evecs[:, :U.K_FMAP].to(device), "m": mass.to(device),
            "V": torch.from_numpy(it["Vmm"]).to(device), "w": torch.from_numpy(it["w"]).to(device),
            "s": cs_ref / it["cs"], "feat_s": time.perf_counter() - t0}


def shard_of(txt: str) -> tuple[int, int]:
    k, n = (int(x) for x in txt.split("/"))
    if not 0 <= k < n:
        raise SystemExit(f"--shard {txt}")
    return k, n


def part_path(tag: str, vname: str, k: int, n: int) -> Path:
    return U.OUT / tag / "parts" / f"{vname}_{k}of{n}.npz"


# ------------------------------------------------------------------------------------------------- run

def run(a) -> None:
    import torch
    v = U.view(a.view, a.spec)
    k_sh, n_sh = shard_of(a.shard)
    out = part_path(a.tag, v["name"], k_sh, n_sh)
    if out.exists():
        print(f"[ulr-eval] {out}: already present, skipping", flush=True)
        return
    os.makedirs(a.cache, exist_ok=True)
    t0 = time.time()
    ok, failed = prepare(v, a.cache, a.workers)
    t_prep = time.time() - t0
    print(f"[ulr-eval] {v['name']}: {len(ok)} meshes prepared in {t_prep:.0f}s, failed {len(failed)} "
          f"{list(failed.values())[:3]}; flipped faces {sum(r['flipped'] for r in ok.values())}", flush=True)
    device = torch.device("cuda")
    net, input_type = U.load_net(Path(a.ckpt), device, a.cache)
    G = {k: on_gpu(net, r, a.cache, v["cs_ref"], device) for k, r in ok.items()}
    t_feat = time.time() - t0 - t_prep
    n = len(v["items"])
    res = {"subjects": np.asarray([s for s, _, _ in v["items"]]), "topologies": np.asarray([t for _, t, _ in v["items"]]),
           "paths": np.asarray([blmm.rel(p) if Path(p).is_absolute() else str(p) for _, _, p in v["items"]]),
           "n_vertices": np.asarray([ok[k]["n"] if k in ok else -1 for k in range(n)]),
           "cs": np.asarray([ok[k]["cs"] if k in ok else np.nan for k in range(n)]),
           "flipped": np.asarray([bool(ok[k]["flipped"]) if k in ok else False for k in range(n)]),
           "prep_s": np.asarray([ok[k]["prep_s"] if k in ok else np.nan for k in range(n)]),
           "feat_s": np.asarray([G[k]["feat_s"] if k in G else np.nan for k in range(n)]),
           "failed": np.asarray([f"{k}|{e}" for k, e in failed.items()], dtype="U300")}
    if k_sh == 0:                                          # (b): template -> mesh, once per view
        T = U.template_gnm()
        rT = U.prep(T["V"], T["F"], a.cache)
        GT = on_gpu(net, {**rT, "Vmm": T["V"].astype(np.float32), "w": np.ones(len(T["V"]), np.float32), "cs": 1.0},
                    a.cache, 1.0, device)
        Ut = np.full((n, T["n_unified"], 3), np.nan)
        tpl_s = np.full(n, np.nan)
        for k, g in G.items():
            t1 = time.perf_counter()
            idx = U.p2p(g["f"], GT["f"], g["e"], GT["e"], GT["m"])       # one vertex of the mesh per vertex of the template
            Y = g["V"][idx].double().cpu().numpy()
            torch.cuda.synchronize()
            tpl_s[k] = time.perf_counter() - t1
            Ut[k] = np.einsum("nkd,nk->nd", Y[T["pos"]], T["bary"])
        res.update(U_tpl=Ut, tpl_s=tpl_s, template_n=len(T["V"]), template_flipped=bool(rT["flipped"]),
                   template_check=T["check_unified"])
        print(f"[ulr-eval] {v['name']}: GNM template ({len(T['V'])} vertices) mapped onto {len(G)} meshes, "
              f"{np.nanmedian(tpl_s) * 1e3:.0f} ms/mesh", flush=True)
    I, J = U.pairs(v["items"], a.pairs == "all_cross")
    sel = np.arange(len(I))[k_sh::n_sh]
    I, J = I[sel], J[sel]
    D = np.full((len(I), 4), np.nan)
    pair_s = np.full(len(I), np.nan)
    t2 = time.time()
    for q, (i, j) in enumerate(zip(I, J)):
        if i not in G or j not in G:
            continue
        t1 = time.perf_counter()
        D[q] = U.pair_rms(G[i], G[j])
        pair_s[q] = time.perf_counter() - t1
        if q % 5000 == 0:
            el = time.time() - t2
            print(f"[ulr-eval] {v['name']} part {k_sh}/{n_sh}: pair {q}/{len(I)}, {el / 60:.1f} min, "
                  f"total estimate {el / (q + 1) * len(I) / 3600:.2f} h", flush=True)
    res.update(pair_i=I, pair_j=J, pair_d=D, pair_cols=np.asarray(["fr", "sr", "fr_b_to_a", "fr_a_to_b"]),
               pair_s=pair_s, pair_set=a.pairs, shard=np.asarray([k_sh, n_sh]), input_type=input_type,
               ckpt=str(a.ckpt), t_prep_s=t_prep, t_feat_s=t_feat, t_pairs_s=time.time() - t2, gpu=torch.cuda.get_device_name(0),
               cs_ref=v["cs_ref"], job=os.environ.get("SLURM_JOB_ID", "none"))
    blmm.atomic_savez(out, **res)
    print(f"[ulr-eval] {v['name']} part {k_sh}/{n_sh}: {len(I)} pairs in {(time.time() - t2) / 60:.1f} min "
          f"({np.nanmedian(pair_s) * 1e3:.0f} ms/pair median), NaN {int(np.isnan(D[:, 0]).sum())} -> {out}", flush=True)


# ----------------------------------------------------------------------------------------------- merge

def tpl_distances(Ut: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(FR mm, SR d_P, diagnostics) of variant (b) from the configurations (n, 1478, 3) in mm, canonical frame:
    ``train_fr_sr.factor`` and the formula of ``save_eval``, imported and not modified."""
    for _p in (U.REPO / "v3_work" / "canonical_gt", U.REPO / "v3_work" / "unified_gt"):
        sys.path.insert(0, str(_p))
    import cgt
    import train_fr_sr as tfs
    cn = cgt.Canon()
    if Ut.shape[1] != len(cn.mu):
        raise SystemExit(f"transferred points {Ut.shape[1]} against the {len(cn.mu)} of the unified region")
    ok = np.isfinite(Ut).all(axis=(1, 2))
    FR, SR = np.full((len(Ut), len(Ut)), np.nan), np.full((len(Ut), len(Ut)), np.nan)
    f = tfs.factor(cn, "famos", np.asarray(Ut[ok], dtype=np.float64))     # to_F("famos") = identity (already mm)
    FR[np.ix_(ok, ok)] = cgt._euclid(f["A"].astype(np.float64), f["A"].astype(np.float64), cn.sp.A, True)
    SR[np.ix_(ok, ok)] = cgt._euclid(f["Z"].astype(np.float64), f["Z"].astype(np.float64), cn.sp.A, True)
    a = f["A"].astype(np.float64).reshape(int(ok.sum()), -1, 3) / np.sqrt(cn.sp.w)[None, :, None]
    diag = {"rigid_robust_converged": int(f["conv"].sum()), "n": int(ok.sum()), "rigid_robust_iter_max": int(f["it"].max()),
            "centroid_size_mm_median": float(np.median(f["S"])),
            "rms_to_mu_mm_median": float(np.median(np.sqrt(np.einsum("v,nv->n", cn.W, ((a - cn.mu) ** 2).sum(-1)))))}
    return FR, SR, diag


def gt_check() -> dict:
    """``tpl_distances`` on the native points of the FaMoS TEST persons (``cgt.native_points``, order of
    ``train_fr_sr.stage_eval``) against ``famos_test_{fr,sr}.npz`` x the unit of the json: maximum deviation."""
    sys.path.insert(0, str(U.REPO / "v3_work" / "canonical_gt"))
    import cgt
    import famos_common as fc
    cn = cgt.Canon()
    nat = cgt.native_points("famos", cn)
    te = np.flatnonzero(nat["split"] == "test")
    te = te[np.argsort([fc.view_id(nat["ids"][i]) for i in te])]
    ids = [fc.view_id(nat["ids"][i]) for i in te]
    FR, SR, _ = tpl_distances(nat["P"][te])
    out = {}
    for g, M in (("fr", FR), ("sr", SR)):
        p = cgt.OUT_DIR / "eval" / f"famos_test_{g}.npz"
        unit = json.loads(p.with_suffix(".json").read_text())["mm_per_unit" if g == "fr" else "dP_per_unit"]
        with np.load(p) as z:
            pos = {str(s): k for k, s in enumerate(z["names"])}
            ref = np.asarray(z["D_orig"], np.float64)[np.ix_([pos[s] for s in ids], [pos[s] for s in ids])] * unit
        out[f"{g}_max_abs"] = float(np.abs(M - ref).max())
        out[f"{g}_max_rel"] = float(np.abs(M - ref).max() / np.median(ref[np.triu_indices(len(ids), 1)]))
    return out


def merge(a) -> None:
    v = U.view(a.view, a.spec)
    root = U.OUT / a.tag
    pat = re.compile(re.escape(v["name"]) + r"_\d+of\d+\.npz")                # not faceverse_neutral_* for faceverse
    parts = sorted(p for p in (root / "parts").glob(f"{v['name']}_*of*.npz") if pat.fullmatch(p.name))
    if not parts:
        raise SystemExit(f"{v['name']}: no part in {root / 'parts'}")
    ns = {int(p.stem.rsplit("of", 1)[1]) for p in parts}
    if len(ns) != 1 or len(parts) != next(iter(ns)):
        raise SystemExit(f"{v['name']}: incomplete or mixed parts {[p.name for p in parts]}")
    n = len(v["items"])
    D = {f"D_pair_{m}": np.full((n, n), np.nan) for m in U.MODES}
    pair_s, info, Ut, IJ = [], {"parts": []}, None, []
    for p in parts:
        with np.load(p) as z:
            if [str(x) for x in z["subjects"]] != [s for s, _, _ in v["items"]]:
                raise SystemExit(f"{p}: meshes different from the view")
            I, J, Dp = z["pair_i"], z["pair_j"], z["pair_d"]
            for c, m in enumerate(U.MODES):
                D[f"D_pair_{m}"][I, J] = D[f"D_pair_{m}"][J, I] = Dp[:, c]
            pair_s.append(z["pair_s"])
            IJ.append(np.stack([I, J], 1))
            if "U_tpl" in z.files:
                Ut, tpl_s = np.asarray(z["U_tpl"]), np.asarray(z["tpl_s"])
                base = {k: np.asarray(z[k]) for k in ("subjects", "topologies", "paths", "n_vertices", "cs", "flipped",
                                                      "prep_s", "feat_s", "failed")}
                info.update(input_type=str(z["input_type"]), ckpt=str(z["ckpt"]), gpu=str(z["gpu"]),
                            template_n=int(z["template_n"]), template_flipped=bool(z["template_flipped"]),
                            cs_ref=float(z["cs_ref"]))
            info["parts"].append({"part": p.name, "job": str(z["job"]), "n_pairs": int(len(I)),
                                  "t_prep_s": float(z["t_prep_s"]), "t_feat_s": float(z["t_feat_s"]),
                                  "t_pairs_s": float(z["t_pairs_s"]), "nan_pairs": int(np.isnan(Dp[:, 0]).sum()),
                                  "pair_set": str(z["pair_set"]) if "pair_set" in z.files else "all_cross"})
    if Ut is None:
        raise SystemExit(f"{v['name']}: part 0 (template) missing")
    FR, SR, diag = tpl_distances(Ut)
    D.update(D_tpl_fr=FR, D_tpl_sr=SR)
    for M in D.values():
        np.fill_diagonal(M, 0.0)
    pair_s = np.concatenate(pair_s)
    IJ = np.unique(np.concatenate(IJ), axis=0)                  # pairs computed by the parts, in order (i, j)
    I, J = IJ[:, 0], IJ[:, 1]
    info.update(view=v["name"], n_meshes=n, n_pairs=int(len(I)), template=diag, gt_check=gt_check(),
                nan={k: int(np.isnan(M[I, J]).sum()) for k, M in D.items()}, failed=[str(x) for x in base["failed"]],
                mesh_flipped=int(base["flipped"].sum()),
                seconds={"prep_per_mesh_median": float(np.nanmedian(base["prep_s"])),
                         "feat_per_mesh_median": float(np.nanmedian(base["feat_s"])),
                         "template_map_per_mesh_median": float(np.nanmedian(tpl_s)),
                         "pair_median": float(np.nanmedian(pair_s)), "pair_mean": float(np.nanmean(pair_s)),
                         "pairs_total_h": float(np.nansum(pair_s) / 3600)},
                vertices={"median": float(np.median(base["n_vertices"])), "max": int(base["n_vertices"].max())},
                **U.stamp())
    blmm.atomic_savez(root / f"{v['name']}.npz", **{k: base[k] for k in ("subjects", "topologies", "paths")}, **D,
                      U_tpl=Ut.astype(np.float32), cs=base["cs"], n_vertices=base["n_vertices"])
    U.atomic_json(root / f"{v['name']}.json", info)
    subj, topo = base["subjects"], base["topologies"]
    csv = root / f"pairs_{v['name']}.csv"
    tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        fh.write("subject_a,topology_a,subject_b,topology_b,d_pair_fr,d_pair_sr,d_tpl_fr,d_tpl_sr\n")
        for i, j in zip(I, J):
            fh.write(f"{subj[i]},{topo[i]},{subj[j]},{topo[j]}," +
                     ",".join(f"{D[k][i, j]:.9g}" for k in ("D_pair_fr", "D_pair_sr", "D_tpl_fr", "D_tpl_sr")) + "\n")
    os.replace(tmp, csv)
    write_plugin(a.tag)
    print(f"[ulr-eval] merge {v['name']}: {len(I)} pairs, NaN {info['nan']}, template {diag}", flush=True)


def write_plugin(tag: str) -> None:
    """``<tag>/fm_plugin.json`` for ``experiments/full_matrix/fm_eval.py``: readings ``pair_*`` and ``tpl_*`` of the matrices
    ``D_*`` of the npz, each with its GT; only the variant chosen by ``select`` declared (zero-shot: check)."""
    sel = U.OUT / "selection.json"
    main = json.loads(sel.read_text())["main"] if sel.exists() else None
    declared = tag == main
    name = f"ULRSSM [{tag}]" + ("" if declared else " (not declared)")
    rd = {"pair_fr": ("per pair, mm", "fr"), "pair_sr": ("per pair, a CS_ref", "sr"),
          "tpl_fr": ("via template, GT FR", "fr"), "tpl_sr": ("via template, GT SR (d_P)", "sr")}
    U.atomic_json(U.OUT / tag / "fm_plugin.json", {
        "label": name, "family": "learned dense correspondence", "declared": declared, "method": "ulrssm",
        "variant": tag, "readings": {r: {"label": f"{name} {lab} ({g.upper()})", "gt": [g]} for r, (lab, g) in rd.items()}})


# ----------------------------------------------------------------------------------------------- smoke

def smoke(a) -> None:
    """Checks 1 and 2 (module docstring)."""
    import torch
    sys.path.insert(0, str(U.ULRSSM_DIR))
    from utils.fmap_util import fmap2pointmap
    os.makedirs(a.cache, exist_ok=True)
    device = torch.device("cuda")
    net, input_type = U.load_net(Path(a.ckpt), device, a.cache)
    perm = U.ulrssm()["Similarity"](tau=U.CFG["tau"], hard=True)
    out = {"ckpt": str(a.ckpt), "input_type": input_type, "equal_fraction": [], "timing": {}, **U.stamp()}
    v = U.view("hifi3d")
    _P.update(view=v, cache=a.cache)
    small = [k for k, (_, t, _) in enumerate(v["items"]) if t in ("down8k", "remesh")][:6]
    prepd = dict(_prep(k) for k in small)
    G = {k: on_gpu(net, r, a.cache, v["cs_ref"], device) for k, r in prepd.items()}
    for i, j in zip(small[0::2], small[1::2]):
        x, y = G[i], G[j]
        fx, fy = x["f"].float(), y["f"].float()
        Pyx = perm(torch.bmm(fy[None], fx[None].transpose(1, 2)))[0]       # validate_single, isometric branch
        et_y = (y["e"].T * y["m"][None])
        Cxy = et_y @ (Pyx @ x["e"])
        ref = fmap2pointmap(Cxy, x["e"], y["e"])
        got = U.p2p(x["f"], y["f"], x["e"], y["e"], y["m"])
        # where the deviation arises: Pyx (argmax of the similarities) and, at equal Pyx, the spectral step (nn_query)
        pyx_ref, pyx_got = Pyx.argmax(1), U._argmax_rows(fy, fx)
        same_c = fmap2pointmap(et_y @ x["e"][pyx_got], x["e"], y["e"])
        diff = ref != got
        mm = torch.linalg.norm(x["V"][ref] - x["V"][got], dim=1)
        rec = {"pair": [v["items"][i][:2], v["items"][j][:2]], "equal": float((~diff).float().mean()),
               "pyx_equal": float((pyx_ref == pyx_got).float().mean()),
               "equal_with_same_pyx": float((same_c == got).float().mean()),
               "mm_between_images_where_different_mean": float(mm[diff].mean()) if diff.any() else 0.0,
               "mm_between_images_where_different_max": float(mm[diff].max()) if diff.any() else 0.0,
               "fr_ref_vs_got": [U.rigid_rms(x["V"][ref], y["V"], y["w"]), U.rigid_rms(x["V"][got], y["V"], y["w"])]}
        out["equal_fraction"].append(rec)
        print(f"[ulr-smoke] pair {i}-{j}: {rec}", flush=True)
    for vn in U.VIEWS:
        v = U.view(vn)
        _P.update(view=v)
        ks = [k for k, (_, t, _) in enumerate(v["items"]) if t in ("original", "up60k", "scan_gallery")][:2]
        t0 = time.perf_counter()
        prepd = dict(_prep(k) for k in ks)
        t1 = time.perf_counter()
        G = {k: on_gpu(net, r, a.cache, v["cs_ref"], device) for k, r in prepd.items()}
        t2 = time.perf_counter()
        d = U.pair_rms(G[ks[0]], G[ks[1]])
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        out["timing"][vn] = {"meshes": [v["items"][k][:2] for k in ks], "n": [prepd[k]["n"] for k in ks],
                             "prep_s": t1 - t0, "feat_s": t2 - t1, "pair_s": t3 - t2, "d": list(d),
                             "flipped": [bool(prepd[k]["flipped"]) for k in ks]}
        print(f"[ulr-smoke] {vn}: {out['timing'][vn]}", flush=True)
    U.atomic_json(U.OUT / "smoke" / f"smoke_{os.environ.get('SLURM_JOB_ID', 'manual')}.json", out)


# ---------------------------------------------------------------------------------------------- select

def select(a) -> None:
    runs = {t: json.loads((U.RUNS / t / "train.json").read_text()) for t in ("faces_xyz", "faces_wks")
            if (U.RUNS / t / "train.json").exists() and (U.RUNS / t / "final.pth").exists()}
    if not runs:
        raise SystemExit("no training completed")
    err = {t: float(r["last_val"]["all"]["err"]) for t, r in runs.items()}
    best = min(err, key=err.get)
    sel = {"rule": "lower mean validation error (validation identities of the generators, original -> original and "
                   "-> noisy), final checkpoint; fixed before evaluating the views",
           "val_err": err, "val_flip": {t: float(r["last_val"]["all"]["flip"]) for t, r in runs.items()},
           "main": best, "ckpt": str((U.RUNS / best / "final.pth").relative_to(U.REPO)), **U.stamp()}
    U.atomic_json(U.OUT / "selection.json", sel)
    for t in ("faces_xyz", "faces_wks", "zeroshot_faust"):
        if (U.OUT / t / "fm_plugin.json").exists():
            write_plugin(t)
    print(f"[ulr-select] {json.dumps(sel)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("smoke", "run", "merge", "select"))
    p.add_argument("--view", default="hifi3d")
    p.add_argument("--spec", type=Path, default=None, help="new view (format in ulr_common.py), e.g. Ava-256")
    p.add_argument("--ckpt", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--cache", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--pairs", choices=("subjects", "all_cross"), default="subjects",
                   help="pairs of different subjects (default, the rows of the matrix) or only different topologies")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    {"smoke": smoke, "run": run, "merge": merge, "select": select}[a.step](a)


if __name__ == "__main__":
    main()

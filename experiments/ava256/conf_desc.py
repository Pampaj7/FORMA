#!/usr/bin/env python3
"""Ava-256, confirmatory test: the descriptors of sect. 9 outside ``conf_eval.py`` on a domain from spec, computation and
reading (PROTOCOL_CONFIRMATORY, sect. 5, 6, 9). Acceptance-tested on HIFI3D with the SAME code (spec
``experiments/ava256/spec/hifi3d_full.json``, ``conf_shakedown.py desc`` and ``desc-eval``).

    experiments/run.sh experiments/ava256/conf_desc.py spectral --spec <json> --workers 64                    (repo)
    EXPERIMENTS_NV=--nv experiments/outlineB/run_o3d.sh experiments/ava256/conf_desc.py varifold --spec <json> [--shard k/n]   (GPU)
    experiments/outlineB/run_o3d.sh experiments/ava256/conf_desc.py icp-same --spec <json> --workers 64
    experiments/baselines/run_bl.sh experiments/ava256/conf_desc.py arcface --spec <json> --stage /tmp/<job> --workers 32
    experiments/competitors/gw_percettivi/gp_run.sh experiments/ava256/conf_desc.py gw-prep|gw-run|gw-merge|perc --spec <json>
    EXPERIMENTS_NV=--nv experiments/run.sh experiments/ava256/conf_desc.py ulr-run --spec <json> --stage /tmp/<job> [--shard k/n]  (GPU, v6)
    v3_work/unified_gt/run.sh experiments/ava256/conf_desc.py ulr-merge --spec <json>                       (v6)
    v3_work/unified_gt/run.sh experiments/ava256/conf_desc.py eval --spec <json> --workers 64     (READS THE GTs of the domain)
    (conf.sbatch, steps desc-*)

Computation (no GT; outputs in ``<work>/desc``, summaries in ``<evidence>/desc``). Meshes = subjects of the spec x 6
topologies (``blmm.register_spec``), crop included: in the matrix the crop rows came from separate scripts
(``fm_varifold.py``, ``fm_compute.py``), here a single computation with the same functions.
  spectral   ShapeDNA, HKS, WKS (``comp_spectral.spectral`` via ``fm_compute._spec``, parameters of
             competitors_hifi3d) -> ``spectral.npz`` (format of ``fm_compute.py spectral``).
  varifold   varifold inner products in mm between all meshes (``bp.varifold_measure``, ``geometric_kernel.
             inner_products`` kind ``varifold``, sigma ``bp.VARIFOLD_SIGMAS_MM``, block 8192 like ``fm_varifold.py``) on
             GPU; rows i with i mod n = k (``--shard k/n``) -> ``varifold_<k>of<n>.npz`` (format of ``bp_varifold.py``).
  icp-same   ICP + Chamfer per pair between DIFFERENT subjects with the SAME topology (the rule of ``fm_compute.icp_same``:
             ``blmm_pairs.run_items`` step ``fast``, modes mm and cs, seed = index of the pair i < j) ->
             ``icp_same_<mode>.npz``. The per-pair NICP on these rows is not computed (as in the matrix).
  arcface    the ArcFace-render teacher of G0 (``g0_teacher.frame`` and ``run``, imported, like ``fm_arcface.py``) on an
             in-memory set = the meshes of the view; expected rotation ``desc.arcface.rotation`` (Ava-256 and HIFI3D:
             ``x180``: R of the frame ~ identity). If the frame check (detector on the renders, no GT) picks another
             unique rotation, that one is used and declared in ``frame_note.json`` (the rule of fm_arcface.py); without a
             unique choice ArcFace is not computed (``na.json``, reported as not applicable) ->
             ``arcface/teacher/<view>/teacher.npz``.
  gw-prep, gw-run[:k/n], gw-merge   Gromov-Wasserstein (``gp_gw.run_prep``, ``run_view``, ``run_merge``) in the
             declared configuration ``desc.gw.config`` on the pairs of ``gp_common.pairs`` (all_cross).
  perc       renders and perceptual features ONLY of the declared variants ``desc.perc.variants`` (sect. 9: the others are not
             computed): ``gp_percettivi._render`` on only the colourings needed, ``extractor``, closed-form LPIPS
             (``lpips_matrix``, ``lpips_check``), outputs with ``gp_common.write_view``.
  ulr-run[:k/n], ulr-merge (v6)   ULRSSM, declared variant ``desc.ulrssm.variant`` (``faces_xyz``): ``ulr_eval.run``
             (meshes prepared as in training, features of the checkpoint of the selection, per pair on the pairs of different
             subjects of ``ulr_common.pairs``, same topology included, and template -> mesh) and ``ulr_eval.merge``
             (via-template variant with ``train_fr_sr.factor``), functions imported unchanged; before: sha256 of
             checkpoint and ``selection.json`` against the spec, variant = that of the selection, ULRSSM clone
             (``ulr_common.ULRSSM_DIR``) at the commit of the spec and without modifications, GPU of class ``desc.ulrssm.gpu``
             (L40S, that of the development evaluation). View from a spec generated as for GW, outputs of ulr_common
             redirected to ``<work>/desc/gp/ulrssm`` (plug-in ``faces_xyz/<view>.npz``: ``D_pair_fr``, ``D_pair_sr``,
             ``D_tpl_fr``, ``D_tpl_sr``); ULRSSM operators in the ``--stage`` cache of the job.
  GW and perceptual: view of ``gp_common.view`` from a generated spec (``<work>/desc/gp_spec.json``: dir, subjects,
  topologies, frame, L_d and CS_ref of ``blmm.params`` of the view of the spec), gp_common folders redirected to
  ``<work>/desc/gp`` (plug-in ``<method>/<variant>/<view>.npz``) and ``<work>/desc/gp_work``; the pilot choices
  (``desc.{gw,perc}.pilot_choice``, sha256 in the spec) copied alongside, checked against the variants of the spec. With
  ``desc.subsample_subjects`` (acceptance test ONLY) GW and perceptual on only the meshes of those subjects.

Reading (``eval``; with ``freeze``, ``conf_common.verify`` FIRST):
  rows = ``conf_eval.build_rows`` (different subjects a < b, different topologies: 597,000 on Ava-256) + same topology
  (different subjects a < b, t_a = t_b, for the 6 topologies: 19,900 x 6 = 119,400, sect. 5); groups ``GROUPS`` from the
  definitions of ``fm_eval.groups_of``: ``nocrop``, ``crop``, ``all_cross``, per perturbation P without crop
  (``with_perturbation``), same topology (``tutte`` and per topology).
  columns: those of ``conf_eval.model_columns`` and ``geo_and_protocols`` (family, uncal. d_F, head, NICP on
  cs template, protocols) + the descriptors: C3M e123 (``columns.desc_models``, ``fact_paired.distances`` with the c of the
  spec), fit B (``<model>_vb_fr``, ``_vb_sr``, ``_vb_comp``: ``vb_beta`` of ``fit_e1.npz`` and ``fit_e2_crop.npz``,
  ``bp.mesh_distances``, composition with the k of ``bp_paired_e2.k_values``), varifold
  (``bp_paired.varifold_distances``), spectral (``fm_eval.spectral_columns``), estimated size (``est_cs``, cs of
  ``blmm.scalars_of``), ArcFace (``arcface_normals``, 1 - cosine), GW and perceptual (``fm_eval.plugin_columns`` on the
  folders ``columns.desc_plugins``: ``plugin:<method>/<variant>|fr`` and ``|sr``; v6: ULRSSM ``|pair_fr``, ``|pair_sr``,
  ``|tpl_fr``, ``|tpl_sr``, each with its own GT); on the same-topology rows ICP +
  Chamfer from ``icp_same``, the per-pair NICP and the protocols do not exist (not applicable on those groups).
  readings (sect. 6), with the replicates of ``conf_eval`` (``default_rng(boot_seed)``, 1000, Spearman weighted c_a c_b of
  ``fm_eval.replicas``): ``confirmatory (+inf)`` = rows with GT and PER-MESH columns of the family finite, per-pair methods
  of the family not finite = +inf; ``masked (descriptive)`` = in addition all the per-pair columns of the
  family finite. A descriptor with holes on those rows goes into a separate step on its valid rows, with the
  references on the same rows (rule of the plug-ins of fm_eval, step ``own rows di <column>``). Records of
  ``fm_eval.records``: Spearman with CI, deltas ``vs_nostro`` (cal. d_F, uncal. d_F for FR, d_P for SR, per seed) and
  ``scala_allineamento``. ``non_risolto`` per group (sect. 8, 9.1, ``unresolved``): failed meshes > 2%, non-finite rows
  > 5%, detector fallbacks > 2% (protocols) on the topologies of the group.
  Outputs in ``<evidence>/desc``: ``spearman.csv``, ``deltas.csv``, ``controls.json``, ``results.md``.
"""

from __future__ import annotations

import os

# one BLAS thread per process (parallelization is per process), like fm.sbatch (spectral) and g0_teacher.py
# (ArcFace), BEFORE numpy; the runners that set the threads (gp_run.sh: GP_THREADS) are not touched
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
for _p in (EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param", EXPERIMENTS / "full_matrix", THIS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import conf_common as cc  # noqa: E402

TOPOS = ("original", "remesh", "down8k", "up60k", "noisy", "crop")       # fm_eval.TOPOS
NOCROP = TOPOS[:-1]
GROUPS = [("nocrop", "-"), ("crop", "crop"), ("all_cross", "-")] + [("with_perturbation", t) for t in NOCROP] + \
    [("same_topology", "tutte")] + [("same_topology", t) for t in TOPOS]
VARIFOLD_BLOCK = 8192
CONF, MASKED = "confirmatory (+inf)", "masked (descriptive)"


def setup(spec: Path) -> tuple[dict, str]:
    """(spec, blmm / bp view registered from the spec)."""
    import bp
    s = cc.load(spec)
    if s.get("freeze"):
        cc.verify(s)
    if s.get("desc", {}).get("subsample_subjects") and not s.get("shakedown"):
        raise SystemExit("desc.subsample_subjects only in the acceptance tests")
    return s, bp.register_spec(s["_path"])


def desc_dir(s: dict) -> Path:
    return cc.work(s) / "desc"


def ev_dir(s: dict) -> Path:
    return cc.evidence(s) / "desc"


def items(name: str) -> list[tuple[str, str, Path]]:
    import blmm
    return [(x, t, blmm.mesh_path(name, x, t)) for x in blmm.subjects(name) for t in blmm.TOPOLOGIES]


def pool(workers: int):
    return mp.get_context("fork").Pool(workers)


def na_mark(s: dict, what: str, why: str) -> None:
    p = desc_dir(s) / "na.json"
    na = json.loads(p.read_text()) if p.exists() else {}
    na[what] = {"motivo": why, **cc.stamp()}
    cc.atomic_json(p, na)
    cc.atomic_json(ev_dir(s) / "na.json", na)


# ------------------------------------------------------------------------------------------ spectral

def step_spectral(spec: Path, workers: int) -> None:
    import blmm
    sys.path.insert(0, str(EXPERIMENTS / "competitors"))
    import fm_compute as fc
    s, name = setup(spec)
    out = desc_dir(s) / "spectral.npz"
    if out.exists():
        print(f"[conf-desc] {out}: already present, skipping", flush=True)
        return
    t0 = time.time()
    it = items(name)
    with pool(workers) as pl:
        res = dict(pl.map(fc._spec, [((x, t), p) for x, t, p in it], chunksize=2))
    rows = [res[(x, t)] for x, t, _ in it]
    arr = {"subjects": np.asarray([x for x, _, _ in it]), "topologies": np.asarray([t for _, t, _ in it]),
           "paths": np.asarray([blmm.rel(p) for _, _, p in it])}
    for f in ("evals", "hks", "wks"):
        arr[f] = np.stack([r[f] for r in rows])
    for f in ("n_components", "n_dropped", "area_raw", "n_verts", "identity_rel_err"):
        arr[f] = np.asarray([r[f] for r in rows])
    blmm.atomic_savez(out, **arr)
    rep = {"meshes": len(it), "components_gt1": int((arr["n_components"] > 1).sum()),
           "identity_rel_err_max": float(arr["identity_rel_err"].max()), "seconds": time.time() - t0, **cc.stamp()}
    cc.atomic_json(ev_dir(s) / "spectral.json", rep)
    print(f"[conf-desc] spectral {name}: {json.dumps(rep)}", flush=True)


# ------------------------------------------------------------------------------------------ varifold

def _measure(task):
    import bp
    name, path = task
    return bp.varifold_measure(name, path)


def step_varifold(spec: Path, shard: str, device: str, workers: int) -> None:
    import torch
    import blmm
    import bp
    sys.path.insert(0, str(EXPERIMENTS / "baselines"))
    import geometric_kernel as gk
    from geometric_matrix import to_device
    s, name = setup(spec)
    k, nsh = (int(x) for x in shard.split("/"))
    out = desc_dir(s) / f"varifold_{k}of{nsh}.npz"
    if out.exists():
        print(f"[conf-desc] {out}: already present, skipping", flush=True)
        return
    it = items(name)
    t0 = time.time()
    with pool(workers) as pl:
        cpu = pl.map(_measure, [(name, p) for _, _, p in it], chunksize=4)
    M = [to_device(m, device) for m in cpu]
    dev = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    print(f"[conf-desc] varifold {name}: {len(M)} measures in {time.time() - t0:.0f}s, device {device} ({dev})", flush=True)
    sig = bp.VARIFOLD_SIGMAS_MM
    n = len(M)
    G = np.full((len(sig), n, n), np.nan)
    rows = [i for i in range(n) if i % nsh == k]
    t1 = time.time()
    for r, i in enumerate(rows):
        for j in range(i, n):
            G[:, i, j] = G[:, j, i] = gk.inner_products(M[i], M[j], sig, kinds=("varifold",),
                                                        block=VARIFOLD_BLOCK)["varifold"].cpu().numpy()
        if r % 50 == 0:
            print(f"[conf-desc] varifold row {r + 1}/{len(rows)}, {time.time() - t1:.0f}s", flush=True)
    blmm.atomic_savez(out, G=G, subjects=np.asarray([x for x, _, _ in it]), topologies=np.asarray([t for _, t, _ in it]),
                      atoms=np.asarray([len(m["areas"]) for m in cpu]), sigmas_mm=np.asarray(sig),
                      cell_mm=bp.VARIFOLD_CELL_MM, rows=np.asarray(rows), block=VARIFOLD_BLOCK, device=dev)
    cc.atomic_json(ev_dir(s) / f"varifold_{k}of{nsh}.json", {"meshes": n, "rows": len(rows), "device": dev,
                                                             "seconds": time.time() - t0, **cc.stamp()})
    print(f"[conf-desc] varifold {name} shard {shard}: {len(rows)} rows in {time.time() - t1:.0f}s -> {out}", flush=True)


def varifold_gram(s: dict) -> tuple[np.ndarray, list]:
    """(G (S, n, n) from the shards, keys); error if a cell is missing (``bp_paired.varifold_gram`` on the folder of the spec)."""
    G, keys = None, None
    parts = sorted(desc_dir(s).glob("varifold_*of*.npz"))
    if not parts:
        raise FileNotFoundError(f"{desc_dir(s)}: varifold missing")
    for p in parts:
        with np.load(p) as z:
            kz = list(zip([str(x) for x in z["subjects"]], [str(t) for t in z["topologies"]]))
            if keys is not None and kz != keys:
                raise SystemExit(f"{p}: meshes different from the other shards")
            keys = kz
            G = np.asarray(z["G"]) if G is None else np.where(np.isfinite(G), G, z["G"])
    if not np.isfinite(G).all():
        raise FileNotFoundError(f"varifold incomplete ({int((~np.isfinite(G)).sum())} cells)")
    return G, keys


# ------------------------------------------------------------------------------------------ ICP, same topology

def step_icp_same(spec: Path, workers: int) -> None:
    import blmm
    import blmm_pairs as bpr
    s, name = setup(spec)
    prm = blmm.params()
    subjects = blmm.subjects(name)
    iu, ju = np.triu_indices(len(subjects), 1)
    for mode in ("mm", "cs"):
        out = desc_dir(s) / f"icp_same_{mode}.npz"
        if out.exists():
            print(f"[conf-desc] {out}: already present, skipping", flush=True)
            continue
        t0 = time.time()
        bpr._C.clear()
        for x in subjects:
            for t in blmm.TOPOLOGIES:
                bpr._C[(x, t)] = blmm.work_coords(name, mode, blmm.mesh_path(name, x, t), prm)
        unit = blmm.unit(name, mode, prm)
        its = [((subjects[i], t), (subjects[j], t), q) for t in blmm.TOPOLOGIES for q, (i, j) in enumerate(zip(iu, ju))]
        with pool(workers) as pl:
            vals, sec, errors = bpr.run_items(pl, its, mode, "fast", 64)
        arr = {f"values_{m}": (v * unit).reshape(len(blmm.TOPOLOGIES), len(iu)) for m, v in vals.items()}
        blmm.atomic_savez(out, **arr, topologies=np.asarray(blmm.TOPOLOGIES), subjects=np.asarray(subjects), iu=iu,
                          ju=ju, unit_mm=unit, mode=mode, n_failed=len(errors), errors=np.asarray(errors[:50], dtype="U300"),
                          seconds=sec)
        rep = {"mode": mode, "pairs": len(its), "failed": len(errors), "s_per_pair_mean": float(np.mean(sec)),
               "seconds": time.time() - t0, **cc.stamp()}
        cc.atomic_json(ev_dir(s) / f"icp_same_{mode}.json", rep)
        print(f"[conf-desc] icp-same {name} {mode}: {json.dumps(rep)}", flush=True)


# ------------------------------------------------------------------------------------------ ArcFace

def arcface_path(s: dict, name: str) -> Path:
    return desc_dir(s) / "arcface" / "teacher" / name / "teacher.npz"


def step_arcface(spec: Path, stage: Path, workers: int) -> None:
    import blmm
    sys.path.insert(0, str(EXPERIMENTS / "diagnostics"))
    import g0_teacher as gt
    s, name = setup(spec)
    cc.require_host(s["desc"]["arcface"]["node"], "ArcFace")          # v7: node of G0 and of the acceptance test
    out = arcface_path(s, name)
    if out.exists():
        print(f"[conf-desc] {out}: already present, skipping", flush=True)
        return
    mesh_root = stage / "meshes"
    mesh_root.mkdir(parents=True, exist_ok=True)
    link = mesh_root / name
    if not link.exists():
        link.symlink_to(cc.rp(s["dir"]).resolve())
    subjects = blmm.subjects(name)
    want = s["desc"]["arcface"]["rotation"]
    gt.G0 = desc_dir(s) / "arcface"
    gt.SETS[name] = ("gen", name, gt.VIEW6, want)
    base = gt.subjects_of
    gt.subjects_of = lambda n: subjects if n == name else base(n)  # noqa: E731
    fc = gt.frame(name, mesh_root)
    note = {"expected": want, "chosen": fc["chosen"], "score": fc["score"]}
    if not fc["agrees"]:
        if fc["chosen"] is None:
            na_mark(s, "arcface_normals", f"frame check without a unique choice ({fc['score']}): ArcFace not computed")
            raise SystemExit(f"{name}: frame check without a unique choice ({fc['score']})")
        gt.SETS[name] = ("gen", name, gt.VIEW6, fc["chosen"])
        fc = gt.frame(name, mesh_root)
    note["used"] = gt.SETS[name][3]
    cc.atomic_json(out.parent / "frame_note.json", note)
    gt.run(name, stage / "render", mesh_root, workers, 512)
    (ev_dir(s) / "arcface").mkdir(parents=True, exist_ok=True)
    for f in ("frame_note.json", "frame_check.json", "timing.json", "camera.json", "arcface_align.json"):
        if (out.parent / f).exists():
            shutil.copyfile(out.parent / f, ev_dir(s) / "arcface" / f)


# ------------------------------------------------------------------------------------------ GW and perceptual

def domain_spec(s: dict, name: str, path: Path) -> Path:
    """Domain spec of ``gp_common.view`` / ``ulr_common.view`` (dir, subjects, topologies, frame, L_d and CS_ref of
    ``blmm.params`` of the view of the spec; ``desc.subsample_subjects`` only in the acceptance tests)."""
    import blmm
    prm = blmm.params()["domains"][name]
    sub = s["desc"].get("subsample_subjects")
    gs = {"name": name, "dir": s["dir"], "subjects": sorted(sub or s["subjects"]), "topologies": s["topologies"],
          "frame": s["frame"], "L": float(prm["L"]), "cs_ref": float(prm["cs_ref"]),
          "note": "generated by conf_desc.py" + (": acceptance-test SUBSAMPLE" if sub else "")}
    cc.atomic_json(path, gs)
    return path


def gp_setup(spec: Path):
    """(spec, view, gp_common spec, modules gc, gp_gw, gp_percettivi) with the folders redirected."""
    import blmm
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "gw_percettivi"))
    import gp_common as gc
    import gp_gw
    import gp_percettivi as gpp
    s, name = setup(spec)
    D = desc_dir(s)
    gc.OUT, gc.WORK = D / "gp", D / "gp_work"
    gp_gw.GW, gp_gw.WORK, gpp.PERC = gc.OUT / "gw", gc.WORK, gc.OUT / "percettivi"
    for kind, key in (("gw", "gw"), ("percettivi", "perc")):
        src = cc.rp(s["desc"][key]["pilot_choice"])
        got = cc.sha256(src)
        if got != s["desc"][key]["pilot_choice_sha256"]:
            raise SystemExit(f"{src}: sha256 {got} different from the spec")
        (gc.OUT / kind).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, gc.OUT / kind / "pilot_choice.json")
    if gp_gw.choice()["config"] != s["desc"]["gw"]["config"]:
        raise SystemExit("GW configuration of the spec different from the pilot choice")
    ch = json.loads((gc.OUT / "percettivi" / "pilot_choice.json").read_text())["choice"]
    if ch != s["desc"]["perc"]["variants"]:
        raise SystemExit(f"perceptual variants of the spec {s['desc']['perc']['variants']} different from the pilot {ch}")
    return s, name, domain_spec(s, name, D / "gp_spec.json"), gc, gp_gw, gpp


def step_gw(spec: Path, what: str, shard: str, workers: int) -> None:
    s, name, gps, gc, gp_gw, _ = gp_setup(spec)
    cfg = s["desc"]["gw"]["config"]
    if what == "prep":
        gp_gw.run_prep(name, gps, workers, cfg.startswith("geo"))
    elif what == "run":
        k, n = (int(x) for x in shard.split("/"))
        for c in gp_gw.components(cfg):
            gp_gw.run_view(name, c, k, n, workers)
    else:
        for c in dict.fromkeys(gp_gw.components(cfg) + [cfg]):
            gp_gw.run_merge(name, gps, c)
        info = json.loads((gc.col_dir("gw", gp_gw.tag(cfg), name) / f"{name}.json").read_text())
        cc.atomic_json(ev_dir(s) / "gw.json", info)


def step_perc(spec: Path, workers: int, device: str) -> None:
    """``gp_percettivi.run_view`` restricted to the declared variants (render, embedding, LPIPS: imported functions)."""
    import torch
    s, name, gps, gc, _, gpp = gp_setup(spec)
    want = s["desc"]["perc"]["variants"]                       # {method: variant}
    todo = {m: v for m, v in want.items() if not gc.out_npz(m, v, name).exists()}
    if not todo:
        print(f"[conf-desc] perceptual {name}: outputs already present, skipping", flush=True)
        return
    gpp.VARIANTS = tuple(sorted(set(want.values())))          # only the colourings of the declared variants
    v = gc.view(name, gps)
    gpp._C.update(view=v, H=gpp.camera(v))
    n = len(v["items"])
    topo = np.asarray([t for _, t, _ in v["items"]])
    t0 = time.time()
    with pool(workers) as pl:
        res = pl.map(gpp._render, list(enumerate(p for _, _, p in v["items"])), chunksize=1)
    t_render = time.time() - t0
    ok = np.asarray([not r["fail"] for r in res])
    fails = [f"{v['items'][r['k']][0]}|{v['items'][r['k']][1]}|{r['fail']}" for r in res if r["fail"]]
    img = np.zeros((n, len(gpp.VARIANTS), 2, len(gpp.YAWS), gpp.SIZE, gpp.SIZE), np.uint8)
    for r in res:
        if not r["fail"]:
            img[r["k"]] = r["img"]
    clipped = np.stack([r["clip"] for r in res])
    cs = np.asarray([r["cs"] for r in res])
    sec_render = np.asarray([r["t"] for r in res])
    deg = np.asarray([r["deg"] / max(r["n_tri"], 1) for r in res])
    del res
    torch.set_num_threads(int(os.environ.get("GP_THREADS", "1")))
    base = {"view": name, "n_meshes": n, "failed": fails, "yaws": list(gpp.YAWS), "size": gpp.SIZE,
            "camera_half_mm": gpp._C["H"], "cam_k": gpp.CAM_K, "L_mm": v["L"], "cs_ref_mm": v["cs_ref"],
            "device": device, "threads": torch.get_num_threads(), "workers_render": workers,
            "rendered_variants": list(gpp.VARIANTS),
            "clipped_meshes": {m: int(clipped[:, k].any(1).sum()) for k, m in enumerate(gc.MODES)},
            "degenerate_triangle_fraction_by_topology": {
                t: {"median": float(np.nanmedian(deg[topo == t])), "max": float(np.nanmax(deg[topo == t]))}
                for t in sorted(set(topo))},
            "render_s_per_mesh_median": float(np.nanmedian(sec_render)), "render_wall_s": t_render,
            "spec": str(gps), **cc.stamp()}
    rep = {}
    for m, var in todo.items():
        q = gpp.VARIANTS.index(var)
        t1 = time.time()
        if m == "lpips":
            model = gpp.lpips_model(device)
            D, check = {}, {}
            for k, mode in enumerate(gc.MODES):
                per = []
                for y in range(len(gpp.YAWS)):
                    M = gpp.lpips_matrix(model, img[:, q, k, y], device)
                    check[f"{mode}|{gpp.YAWS[y]:+.0f}"] = gpp.lpips_check(model, img[:, q, k, y], M, device)
                    per.append(M)
                M = np.mean(per, axis=0)
                M[~ok] = M[:, ~ok] = np.nan
                np.fill_diagonal(M, 0.0)
                D[mode] = M
            info = {**base, "method": m, "variant": var, "wall_s": time.time() - t1, "check_gram_vs_forward_max_abs":
                    check, "distance": "mean over the 3 views of LPIPS 0.1 alex between the renders of the same view (Gram)"}
            gc.write_view(m, var, v, D, {"cs": cs}, info)
        else:
            f = gpp.extractor(m, device)
            E, D = {}, {}
            for k, mode in enumerate(gc.MODES):
                E[mode] = f(img[:, q, k].reshape(-1, gpp.SIZE, gpp.SIZE)).reshape(n, len(gpp.YAWS), -1)
                Z = E[mode].astype(np.float64).mean(1)
                Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
                M = np.clip(1.0 - Z @ Z.T, 0.0, None)
                M[~ok] = M[:, ~ok] = np.nan
                np.fill_diagonal(M, 0.0)
                D[mode] = 0.5 * (M + M.T)
            info = {**base, "method": m, "variant": var, "embed_wall_s": time.time() - t1,
                    "distance": "1 - cosine between embeddings averaged over the views and renormalized"}
            gc.write_view(m, var, v, D, {f"E_{x}": E[x].astype(np.float32) for x in gc.MODES} | {"cs": cs}, info)
        rep[f"{m}/{var}"] = {k: info[k] for k in info if k not in base or k in ("failed", "clipped_meshes")}
        print(f"[conf-desc] perceptual {name} {m} {var}: {n} meshes in {time.time() - t1:.0f}s", flush=True)
    cc.atomic_json(ev_dir(s) / "perc.json", {"base": base, "variants": rep})


# ------------------------------------------------------------------------------------------ ULRSSM (v6)

def ulr_setup(spec: Path):
    """(spec, view, ulr_common spec, ulr_eval module, checkpoint) with the checks of ``desc.ulrssm`` and the outputs of
    ulr_common redirected to ``<work>/desc/gp/ulrssm``."""
    import subprocess
    sys.path.insert(0, str(EXPERIMENTS / "competitors" / "ulrssm"))
    import ulr_common as U
    import ulr_eval as ue
    s, name = setup(spec)
    u = s["desc"]["ulrssm"]
    for key in ("checkpoint", "selection"):
        got = cc.sha256(cc.rp(u[key]))
        if got != u[f"{key}_sha256"]:
            raise SystemExit(f"ULRSSM {key}: sha256 {got} different from the spec")
    sel = json.loads(cc.rp(u["selection"]).read_text())
    if sel["main"] != u["variant"] or cc.rp(sel["ckpt"]).resolve() != cc.rp(u["checkpoint"]).resolve():
        raise SystemExit(f"ULRSSM: selection {sel['main']} / {sel['ckpt']} different from the spec")
    git = ["git", "-C", str(U.ULRSSM_DIR)]
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    if head != u["commit"] or head != U.ULRSSM_COMMIT or dirty:
        raise SystemExit(f"ULRSSM clone {U.ULRSSM_DIR}: commit {head}, expected {u['commit']}, modifications {dirty[:200]!r}")
    U.OUT = desc_dir(s) / "gp" / "ulrssm"
    U.OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cc.rp(u["selection"]), U.OUT / "selection.json")
    return s, name, domain_spec(s, name, desc_dir(s) / "ulr_spec.json"), ue, cc.rp(u["checkpoint"])


def step_ulr(spec: Path, what: str, shard: str, workers: int, stage: Path | None) -> None:
    s, name, us, ue, ck = ulr_setup(spec)
    u = s["desc"]["ulrssm"]
    a = argparse.Namespace(view=name, spec=us, shard=shard, tag=u["variant"], ckpt=str(ck), cache=str(stage or ""),
                           workers=workers, pairs="subjects")
    if what == "run":
        import torch
        if not torch.cuda.is_available() or u["gpu"] not in torch.cuda.get_device_name():
            raise SystemExit(f"ULRSSM: GPU required {u['gpu']}")
        os.makedirs(a.cache, exist_ok=True)
        ue.run(a)
    else:
        ue.merge(a)
        cc.atomic_json(ev_dir(s) / "ulrssm.json",
                       json.loads((ue.U.OUT / u["variant"] / f"{name}.json").read_text()))
        # v7: readings declared on Ava-256 = desc.ulrssm.readings_declared (pair_fr, tpl_sr); the others declared false
        pj = ue.U.OUT / u["variant"] / "fm_plugin.json"
        cfg = json.loads(pj.read_text())
        for r, info in cfg["readings"].items():
            info["declared"] = r in u["readings_declared"]
        cc.atomic_json(pj, cfg)


# ------------------------------------------------------------------------------------------ reading: columns

def same_rows(R: dict, zes) -> dict:
    """The same-topology rows (different subjects a < b, t_a = t_b) appended to those of ``conf_eval.build_rows``."""
    idx, n = R["idx"], len(R["subjects"])
    i, j = np.triu_indices(n, 1)
    add = {k: [R[k]] for k in ("sa", "sb", "ia", "ib", "ta", "tb")}
    for t in zes.TOPOLOGIES:
        r = idx.rows(t)
        for k, v in (("sa", i), ("sb", j), ("ia", r[i]), ("ib", r[j]), ("ta", np.full(len(i), t)),
                     ("tb", np.full(len(i), t))):
            add[k].append(v)
    return {**R, **{k: np.concatenate(v) for k, v in add.items()}, "n_cross": len(R["sa"])}


def fill_icp_same(s: dict, R: dict, X: dict) -> dict:
    """ICP + Chamfer on the same-topology rows from ``icp_same_<mode>.npz``; per-pair NICP NaN on those rows."""
    same = R["ta"] == R["tb"]
    sub = R["subjects"]
    info = {}
    for mode in ("mm", "cs"):
        p = desc_dir(s) / f"icp_same_{mode}.npz"
        c = f"{mode}_rigid_icp_chamfer"
        if f"{mode}_nicp_p2tri" in X:
            X[f"{mode}_nicp_p2tri"][same] = np.nan
        if c not in X:
            continue
        X[c][same] = np.nan
        if not p.exists():
            info[c] = "icp_same missing"
            continue
        with np.load(p) as z:
            if [str(x) for x in z["subjects"]] != sub:
                raise SystemExit(f"{p}: subjects different from the spec")
            q = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(z["iu"], z["ju"]))}
            tk = {str(t): k for k, t in enumerate(z["topologies"])}
            vals = np.asarray(z["values_rigid_icp_chamfer"], np.float64)
        rows = np.flatnonzero(same)
        X[c][rows] = vals[[tk[t] for t in R["ta"][rows]], [q[(a, b)] for a, b in zip(R["sa"][rows], R["sb"][rows])]]
        info[c] = {"rows": int(len(rows)), "nonfinite": int((~np.isfinite(X[c][rows])).sum())}
    return info


def need(s: dict, path: Path, what: str, absent: dict) -> bool:
    """Is the source there? In the acceptance tests an absence is recorded; on Ava-256 it is an error, except the not applicable ones of
    ``na.json`` (ArcFace without frame choice)."""
    if path.exists():
        return True
    na = desc_dir(s) / "na.json"
    if na.exists() and what in json.loads(na.read_text()):
        absent[what] = json.loads(na.read_text())[what]["motivo"]
        return False
    if s.get("shakedown"):
        absent[what] = f"{path} missing (acceptance test)"
        return False
    raise SystemExit(f"{what}: {path} assente")


def fit_hosts(s: dict, root: Path) -> dict:
    """{fit B file: node} from ``fit.npz``, ``fit_e1.npz``, ``fit_e2_crop.npz``: must be ``nodes.bp`` (like the R6
    head). An output without ``host`` (development fits before v8) is allowed only in the acceptance tests."""
    out = {}
    for f in ("fit.npz", "fit_e1.npz", "fit_e2_crop.npz"):
        with np.load(root / f) as z:
            h = str(z["host"]) if "host" in z.files else None
        out[f] = h
        if h is None and s.get("shakedown"):
            continue
        if h is None or h.split(".")[0] != s["nodes"]["bp"].split(".")[0]:
            raise SystemExit(f"{root / f}: fit B from node {h}, mandated {s['nodes']['bp']}")
    return out


def desc_columns(s: dict, name: str, R: dict, fm) -> tuple[dict, dict, dict, dict]:
    """({column: vector over the rows}, {column: failed meshes}, plug-in metadata, checks) of the descriptors."""
    import conf_eval as ce
    import bp
    import bp_paired as bpp
    import bp_paired_e2 as bpe2
    blmm, fp = fm.blmm, fm.fp
    idx, ia, ib = R["idx"], R["ia"], R["ib"]
    D, cols, failed, ctrl, absent = {}, {}, {}, {}, {}
    for arm, m in (s["columns"].get("desc_models") or {}).items():          # C3M e123
        if not need(s, cc.rp(m["embeddings"]), arm, absent):
            continue
        Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{arm}: embedding with checkpoint {ck}, expected {m['checkpoint']}")
        for k, d in fp.distances(Z, ia, ib, ck, (float(m["c"]), float(m["c"]))).items():
            if k in ("form_cal", "form", "shape"):
                cols[f"{arm}|{k}"] = d
                failed[f"{arm}|{k}"] = ~np.isfinite(Z).all(1)
    K = bpe2.k_values()
    for m in bp.MODELS:                                                     # fit B
        root = bp.out_dir(name, m)
        if not need(s, root / "fit_e1.npz", f"{m}_vb", absent):
            continue
        hosts = fit_hosts(s, root)                                         # v8: mandated node of fit B
        ctrl[f"{m}_hosts"] = hosts
        ctx = bpe2.fit_context(name, m)
        beta = np.full((len(idx.keys), ctx["k_id"]), np.nan)
        seen = np.zeros(len(idx.keys), bool)
        ref = None
        for f in ("fit_e1.npz", "fit_e2_crop.npz"):
            with np.load(root / f) as z:
                pos = np.asarray([idx.pos[k] for k in fm.keys_of(z)])
                beta[pos], seen[pos] = np.asarray(z["vb_beta"]), True
                if f == "fit_e1.npz":
                    ref = (pos, {d: np.asarray(z[f"D_vb_{d}"]) for d in ("fr", "sr")})
        if not seen.all():
            raise SystemExit(f"{m}: fit B missing for {int((~seen).sum())} meshes")
        Dm = bp.mesh_distances(beta, ctx)
        ctrl[f"{m}_vb_nocrop_vs_saved_max_abs"] = {d: float(np.nanmax(np.abs(Dm[d][np.ix_(ref[0], ref[0])] - ref[1][d])))
                                                   for d in ("fr", "sr")}
        D[f"{m}_vb_fr"], D[f"{m}_vb_sr"] = Dm["fr"], Dm["sr"]
        D[f"{m}_vb_comp"] = bp.composition(bp.identity_sizes(beta, ctx), Dm["sr"], ctx, K[m])
        for d in ("fr", "sr", "comp"):
            failed[f"{m}_vb_{d}"] = ~np.isfinite(beta).all(1)
    try:                                                                    # varifold
        G, kv = varifold_gram(s)
        o = fm.ordered(kv, idx)
        D["varifold"] = bpp.varifold_distances(G[:, o][:, :, o])
    except FileNotFoundError as e:
        if not s.get("shakedown"):
            raise SystemExit(f"varifold: {e}")
        absent["varifold"] = str(e)
    sp = desc_dir(s) / "spectral.npz"                                       # spectral
    if need(s, sp, "spectral", absent):
        with np.load(sp) as z:
            o = fm.ordered(fm.keys_of(z), idx)
        D.update(fm.spectral_columns(sp, o))
    sc = blmm.scalars_of(name)                                              # estimated size
    D["est_cs"] = fm.log_abs([sc[blmm.rel(blmm.mesh_path(name, x, t))]["cs"] for x, t in idx.keys])
    ap = arcface_path(s, name)                                              # ArcFace
    if need(s, ap, "arcface_normals", absent):
        with np.load(ap) as z:
            D["arcface_normals"] = fm.cosine(np.asarray(z["Z"], np.float64)[fm.ordered(fm.keys_of(z), idx)])
    gp = s["columns"]["desc_plugins"]                                       # GW and perceptual
    dirs = [(f"{m}/{v}", cc.rp(gp["root"]) / m / v) for m, v in gp["variants"].items()]
    P, pmeta, missing = fm.plugin_columns(gp.get("view", name), idx.keys, dirs)
    ud = (s["desc"].get("ulrssm") or {}).get("readings_declared")      # v7: undeclared ULRSSM readings
    for c in P:
        if c.startswith("plugin:ulrssm/") and ud is not None and c.split("|", 1)[1] not in ud:
            lab, fam, _, ours = pmeta[c]
            pmeta[c] = (f"{lab} (lettura not declared)", fam, (), ours)   # declared = False for both GTs
    for m in missing:
        if not s.get("shakedown"):
            raise SystemExit(f"plug-in {m}: no file for the view")
        absent[m] = "plug-in without files for the view (acceptance test)"
    for c, M in D.items():
        cols[c] = M[ia, ib]
    for c, M in P.items():
        cols[c] = M[ia, ib]
    ctrl["absent"] = absent
    ctrl["plugin_dirs"] = [str(d) for _, d in dirs]
    return cols, failed, pmeta, ctrl


# ------------------------------------------------------------------------------------------ reading: replicates

def topos_of(g: tuple) -> list:
    ins, p = g
    if ins in ("crop", "all_cross") or (ins == "same_topology" and p == "tutte"):
        return list(TOPOS)
    if ins == "same_topology":
        return [p]
    return list(NOCROP)


def unresolved(col: str, g: tuple, rows: np.ndarray, X: dict, failed: dict, fb, R: dict) -> str:
    """Reasons of sect. 8 / 9.1 for the column in the group (rows of the group before any mask)."""
    from conf_eval import MESH_FAIL_MAX, PROTOCOLS, ROW_MISS_MAX
    from conf_protocols import FALLBACK_MAX
    why = []
    if len(rows):
        miss = float((~np.isfinite(X[col][rows])).mean())
        if miss > ROW_MISS_MAX:
            why.append(f"non-finite rows {miss:.2%} > {ROW_MISS_MAX:.0%}")
    tp = topos_of(g)
    if col in failed:
        k = np.asarray([t in tp for _, t in R["idx"].keys])
        fr = float(failed[col][k].mean())
        if fr > MESH_FAIL_MAX:
            why.append(f"mesh fallite {fr:.2%} > {MESH_FAIL_MAX:.0%}")
    if col in PROTOCOLS and fb is not None:
        f = sum(fb.get(t, 0) for t in tp) / (len(tp) * len(R["subjects"]))
        if f > FALLBACK_MAX:
            why.append(f"detector fallbacks {f:.2%} > {FALLBACK_MAX:.0%}")
    return "; ".join(why)


def meta_of(fm, X: dict, pmeta: dict) -> dict:
    """{column: (label, family, declared GTs, ours)} for ``fm_eval.records``."""
    meta = {**fm.METHODS, **pmeta}
    for c in X:
        if c in meta:
            continue
        if c in ("now_original", "now_metrical", "realy", "stirling"):
            meta[c] = (f"{c} (detector landmarks, lmk_det)", "protocols", ("fr", "sr"), False)
        elif c.startswith("head_"):
            sd, k = c[5:].split("|")
            meta[c] = (f"testa adattata {sd}, {'d_P' if k == 'shape' else 'd_F'}", "ours",
                       ("sr",) if k == "shape" else ("fr",), True)
        else:
            meta[c] = (c, "altro", ("fr", "sr"), False)
    return meta


def reading(name: str, X: dict, gt: dict, R: dict, mask: np.ndarray, counts, seed: int, meta: dict, tag: str,
            workers: int, fm) -> tuple[list, list, dict]:
    """Spearman and delta (``fm_eval.records``) of the valid methods on all the rows of each part (different topologies,
    same topology) within the mask; the methods with holes in a part, in a step on their valid rows."""
    same = R["ta"] == R["tb"]
    G = {g: r for g, r in fm.groups_of(R["ta"], R["tb"], mask).items() if g in GROUPS}
    parts = {"cross": [g for g in G if g[0] != "same_topology"], "same": [g for g in G if g[0] == "same_topology"]}
    sel = {"cross": mask & ~same, "same": mask & same}
    S, Dl, info = [], [], {"rows": {f"{g[0]}|{g[1]}": int(len(r)) for g, r in G.items()}, "partial": {}}
    n = len(R["subjects"])
    for part, gk in parts.items():
        if not sel[part].any():
            continue
        valid = {c: ~np.isnan(v[sel[part]]) for c, v in X.items()}
        full = [c for c in X if valid[c].all()]
        groups = {g: G[g] for g in gk}
        V = fm.replicas({c: X[c] for c in full}, gt, R["sa"], R["sb"], counts, groups, full, workers)
        s_, d_ = fm.records(name, V, gk, groups, full, meta, seed, n, tag=tag)
        S += s_
        Dl += d_
        refs = [r for r in sorted({r for g in ("fr", "sr") for r in fm.REF[g]}) if r in full]
        for c in X:
            if c in full or not valid[c].any():
                continue
            m2 = sel[part] & ~np.isnan(X[c])
            g2 = {g: r for g, r in fm.groups_of(R["ta"], R["tb"], m2).items() if g in gk}
            V2 = fm.replicas({m: X[m] for m in refs + [c]}, gt, R["sa"], R["sb"], counts, g2, refs + [c], workers)
            s2, d2 = fm.records(name, V2, list(g2), g2, refs + [c], meta, seed, n, tag=f"own rows di {c}, {tag}")
            S += [r for r in s2 if r["colonna"] == c]
            Dl += [r for r in d2 if r["tipo"] == "vs_nostro"]
            info["partial"][f"{part}|{c}"] = int(m2.sum())
    return S, Dl, info


def step_eval(spec: Path, workers: int, n_boot: int) -> None:
    import pandas as pd
    import conf_eval as ce
    t0 = time.time()
    s, name = setup(spec)                                         # verify (freeze) BEFORE reading the data
    if s.get("pairs"):
        raise SystemExit("conf_desc eval: spec with the pair subsample (only the acceptance tests of the protocols)")
    import fm_eval as fm
    fp, be, blmm = fm.fp, fm.be, fm.blmm
    R = same_rows(ce.build_rows(s, be.zes), be.zes)
    gt = ce.gt_columns(s, R, be.zsum)
    X, failed, info_m = ce.model_columns(s, R, fp)
    # the descriptors BEFORE geo_and_protocols: with ``columns.blmm_root`` (acceptance test) that one redirects the blmm folder
    # of the view to the development matrices; fit B and estimated size read params and scalars of the view of the spec
    Xd, fd, pmeta, info_d = desc_columns(s, name, R, fm)
    Xg, fg, info_g = ce.geo_and_protocols(s, R, fm, blmm)
    X.update(Xg)
    failed.update(fg)
    info_same = fill_icp_same(s, R, X)
    same = R["ta"] == R["tb"]
    for c in ("now_original", "now_metrical", "realy", "stirling"):          # protocols: different topologies only
        if c in X:
            X[c][same] = np.nan
    X.update(Xd)
    failed.update(fd)
    fb = ce.fallback_of(s)
    n = len(R["subjects"])
    rng = np.random.default_rng(int(s["boot_seed"]))
    counts = [np.ones(n, dtype=np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]
    mesh_cols, pair_cols = ce.family()
    mesh_cols = [c for c in mesh_cols if c in X]
    pair_cols = [c for c in pair_cols if c in X]
    defined = {c: ~same | np.isfinite(X[c][same]).any() for c in pair_cols}     # NICP and protocols: not on same topology
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"])
    mask_c = gok & np.all([np.isfinite(X[c]) for c in mesh_cols], axis=0)
    mask_m = mask_c & np.all([np.isfinite(X[c]) | ~defined[c] for c in pair_cols], axis=0)
    Xc = {c: (np.where(np.isfinite(v), v, np.where(defined[c], np.inf, np.nan)) if c in pair_cols else v)
          for c, v in X.items()}
    meta = meta_of(fm, X, pmeta)
    seed = int(s["boot_seed"])
    S1, D1, i1 = reading(name, Xc, gt, R, mask_c, counts, seed, meta, CONF, workers, fm)
    S2, D2, i2 = reading(name, X, gt, R, mask_m, counts, seed, meta, MASKED, workers, fm)
    allg = fm.groups_of(R["ta"], R["tb"], np.ones(len(same), bool))
    for r in S1 + S2:
        g = (r["insieme_righe"], r["perturbazione"])
        r["non_risolto"] = unresolved(r["colonna"], g, allg[g], X, failed, fb, R) if r["colonna"] in X else ""
    out = ev_dir(s)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(S1 + S2).to_csv(out / "spearman.csv", index=False)
    pd.DataFrame(D1 + D2).to_csv(out / "deltas.csv", index=False)
    ctrl = {"spec": s["_path"], "boot_seed": seed, "n_boot": n_boot, "subjects": n, "rows": int(len(same)),
            "rows_cross": int((~same).sum()), "rows_same": int(same.sum()),
            "rows_mask_confirmatory": int(mask_c.sum()), "rows_mask_masked": int(mask_m.sum()),
            "reading_confirmatory": i1, "reading_masked": i2, "columns": sorted(X),
            "rows_nonfinite_by_column": {c: int((~np.isfinite(v)).sum()) for c, v in X.items()},
            "meshes_failed_by_column": {c: int(v.sum()) for c, v in failed.items()}, "fallback": fb,
            "icp_same": info_same, "desc": info_d, "models": info_m, "geo_protocols": info_g,
            "seconds": time.time() - t0, "modules_sha256": cc.loaded_modules(), **cc.stamp()}
    cc.atomic_json(out / "controls.json", ctrl)
    write_results(out, pd.DataFrame(S1 + S2), ctrl)
    print(f"[conf-desc] reading {name}: {len(S1) + len(S2)} Spearman, {len(D1) + len(D2)} deltas, "
          f"{time.time() - t0:.0f}s", flush=True)


def write_results(out: Path, S, ctrl: dict) -> None:
    f3 = lambda x, lo, hi: f"{x:.3f} [{lo:.3f}, {hi:.3f}]"      # noqa: E731
    L = ["# Confirmatory test: descriptors (sect. 9) and descriptive groups", "",
         f"Generated by `experiments/ava256/conf_desc.py eval` (spec `{ctrl['spec']}`). Replicate seed {ctrl['boot_seed']}, "
         f"{ctrl['n_boot']} replicates, {ctrl['subjects']} subjects; rows {ctrl['rows']} ({ctrl['rows_cross']} with different "
         f"topologies, {ctrl['rows_same']} with the same topology), confirmatory mask {ctrl['rows_mask_confirmatory']}, "
         f"masked {ctrl['rows_mask_masked']}. No confirmatory reading: everything descriptive. Missing sources: "
         f"{ctrl['desc']['absent'] or 'none'}.", "",
         "Spearman, confirmatory reading (+inf), main groups:", "",
         "| column | GT | nocrop | crop | all_cross | unresolved |", "|---|---|---|---|---|---|"]
    x = S[S["passo"].str.endswith(CONF)]
    for (c, g), y in x.groupby(["colonna", "gt"], sort=True):
        cell = []
        for ins in ("nocrop", "crop", "all_cross"):
            z = y[y["insieme_righe"] == ins]
            cell.append(f3(z["rho"].iloc[0], z["ic_lo"].iloc[0], z["ic_hi"].iloc[0]) if len(z) else "-")
        nr = "; ".join(sorted({v for v in y["non_risolto"] if v}))
        L.append(f"| {c} | {g} | {' | '.join(cell)} | {nr or '-'} |")
    L += ["", "Groups per perturbation and same topology, deltas `vs_nostro` and the masked reading: `spearman.csv`, "
          "`deltas.csv`.", ""]
    (out / "results.md").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("spectral", "varifold", "icp-same", "arcface", "gw-prep", "gw-run", "gw-merge", "perc",
                                    "ulr-run", "ulr-merge", "eval"))
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--stage", type=Path, default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    if a.step == "spectral":
        step_spectral(a.spec, a.workers)
    elif a.step == "varifold":
        step_varifold(a.spec, a.shard, a.device, a.workers)
    elif a.step == "icp-same":
        step_icp_same(a.spec, a.workers)
    elif a.step == "arcface":
        step_arcface(a.spec, a.stage, a.workers)
    elif a.step.startswith("gw-"):
        step_gw(a.spec, a.step[3:], a.shard, a.workers)
    elif a.step == "perc":
        step_perc(a.spec, a.workers, a.device)
    elif a.step.startswith("ulr-"):
        step_ulr(a.spec, a.step[4:], a.shard, a.workers, a.stage)
    else:
        step_eval(a.spec, a.workers, a.n_boot)


if __name__ == "__main__":
    main()

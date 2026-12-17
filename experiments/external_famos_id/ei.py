#!/usr/bin/env python3
"""External validation on FaMoS TEST: identity recognition on RAW scans, label = same person,
no geometric GT. Rules in ``experiments/runs/evidence/external_famos_id/PROTOCOL.md`` (written before the numbers).
The implementations of the methods are those of the matrix, imported: here only the selection, the shared preparation,
the pairs and the recognition metrics.

    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py select
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py render-raw --set eval --workers 16
    experiments/recon/run_recon.sh mica experiments/competitors/protocols/pr_noise_detect.py --dir <DATA>/eval/raw_det
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py patch --set eval --workers 16
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py render-patch --set eval --workers 16
    experiments/recon/run_recon.sh mica experiments/competitors/protocols/pr_noise_detect.py --dir <DATA>/eval/patch_det
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py lmk --set eval --workers 16
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py prep-report --set pilot|eval
    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/external_famos_id/ei.py embed --checkpoint <pth> --model <name>  (GPU)
    EXPERIMENTS_NV=--nv experiments/run.sh experiments/external_famos_id/ei.py ulrssm                                                   (GPU)
    experiments/outlineB/run_o3d.sh experiments/external_famos_id/ei.py icp --workers 64
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py now --workers 64
    experiments/competitors/gw_percettivi/gp_run.sh experiments/external_famos_id/ei.py gw --workers 64
    v3_work/unified_gt/run.sh experiments/external_famos_id/ei.py eval
    (ei.sbatch: one step per job; operators and scale table of ours are steps of ei.sbatch)

**Selection** (``select``, deterministic, no distance): subjects = the 15 of FaMoS TEST (``split.json``); sequences =
``K_SEQ`` drawn with ``SEED`` among those with at least one scan for ALL the subjects, the same for all; for every
(subject, sequence) one frame among the scans on disk, drawn with ``[SEED, number of the subject, crc32 of the
sequence]``. The scans on disk are the pool of ``famos_test_view.py`` (up to 3 per sequence, chosen back then with
``expr_mm`` of the registration: no identity distance). The pilot of the preparation (``--set pilot``) uses
``N_PILOT_SEQ`` NOT selected sequences, same rule: never the evaluated scans. Outputs: ``selection.json`` and
``spec_<set>.json`` (format of ``pr_common`` / ``ulr_common`` / ``gp_common``: subject = view_id, topology = sequence,
identity frame, L and CS_ref of the ``famos`` domain of the matrix) in the evidence folder.

**Preparation** (identical for all methods; no FLAME registration): (1) frontal render of the raw scan
in mm in the acquisition frame (``pr_noise.render_mesh``, unchanged: camera on the +z axis, the FaMoS frame has +y up
and the face towards +z), 68 insightface ``1k3d68`` landmarks (``pr_noise_detect.py --dir``), back-projection with the camera
ray (the lines of the ``det`` condition of ``pr_noise._prep_task``, in ``backproject``); (2) NoW patch with the 7
detected landmarks (``famos_test_view.canonical_patch``: similarity on the T7 template, crop ``compute_mask``,
cleaning, ``bfs_orient``, 5215 triangles), brought back to mm by dividing by the scale of the similarity (like
``blmm.to_mm`` for FaMoS): ``<DATA>/<set>/npz/<view_id>_GTready_<sequence>.npz`` (V mm, F); (3) the landmarks of the
NoW protocols are detected again on the patch with the same chain (the ``lmk_det`` of the matrix).

**Methods** (distances on all the pairs i < j of the N scans, same pairs for all): ours (factorized s1234 and
s2345, epoch072 EMA: ``ws3b_latent.encode`` inside ``eval_v3.py`` with the scale table of the patch in mm, then
``fact_paired.distances``: uncal. d_F, cal. d_F with c of ``factorized_calibration.csv``, d_P); ICP + Chamfer in mm and
cs (``blmm_pairs.run_items`` / ``blmm.pair_metrics``, X = lower index, seed ``blmm.mesh_seed`` of the names, the FaMoS rule
in blmm_pairs); original and metrical NoW (``pr_run.one_pair``, mean of the two directions, crop ``pm.crop`` with the
detected landmarks, ``--now-opt`` 0); per-pair ULRSSM ``faces_xyz`` (``ulr_eval._prep``, ``on_gpu``,
``ulr_common.pair_rms``: readings mm and cs); GW ``euclid|128|cgw2`` (``gp_gw.run_prep`` and ``solve_pairs``: mm and cs). Every
step has a reproduction check against the values of the matrix on the 15 gallery scans of FaMoS TEST
(``controls``).

**Metrics** (``eval``): rank-1 and mAP (every scan is the query, the gallery all the others), verification AUC and EER
(same-person pairs against different persons); non-finite distance = +inf. 95% percentile CI with 1000 replicates over
subjects (``famos_eval.bootstrap_counts(15, 1000, BOOT_SEED)``, the FaMoS TEST replicates of the matrix); paired deltas
ours - competitor on the same replicates (EER: competitor - ours; positive = ours better). Descriptive.

Data derived from FaMoS (MPI license) only in ``datasets/FAMOS/external_id`` (outside git); in git only names, aggregate
numbers and checks.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
PROT = EXPERIMENTS / "competitors" / "protocols"
ULR = EXPERIMENTS / "competitors" / "ulrssm"
GP = EXPERIMENTS / "competitors" / "gw_percettivi"
for _p in (EXPERIMENTS / "famos", EXPERIMENTS / "recon", PROT, EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import famos_common as fc  # noqa: E402

EVID = EXPERIMENTS / "runs" / "evidence" / "external_famos_id"
DATA = REPO / "datasets" / "FAMOS" / "external_id"
SETS = ("eval", "pilot")
VNAME = {"eval": "external_id", "pilot": "external_id_pilot"}
SEED, K_SEQ, N_PILOT_SEQ = 20261013, 10, 2
BOOT_SEED, N_BOOT = 1234, 1000
GW_CFG = "euclid|128|cgw2"
MEM_CAP_GB = 12
_CK = "experiments/runs/evidence/trainer_v3/ablations/c3f_runs"
_RUN = ("v3_mixed_xtopo_xyz_dn_rank0.50_id0.25_z256_w128_b4_bs5_poolmeanmax_noise60_sampler-balanced_pooling-area_"
        "meanmax_inputnorm-global_areaweights-smooth_emadecay-0.999_head-factorized_seed")
CKPT = {"factorized_s1234": REPO / _CK / "factorized" / f"{_RUN}1234__1f5d4a90" / "checkpoints" / "epoch072_ema.pth",
        "factorized_s2345": REPO / _CK / "factorized_s2345" / f"{_RUN}2345__4de9be29" / "checkpoints" / "epoch072_ema.pth"}
# latents of the matrix for FaMoS TEST (eval_famos_v3.py): check of the embedding
EMB_REF = {"factorized_s1234": "v3factorizede072full", "factorized_s2345": "v3factorizeds2345e072full"}
ULR_CKPT = EXPERIMENTS / "runs" / "competitors_ulrssm" / "faces_xyz" / "final.pth"
# tolerances of the reproduction checks (fixed before running them)
TOL = {"backproject_mm": 1e-9, "render_px": 0, "icp_mm": 1e-6, "now_mm": 1e-4, "gw_mm": 1e-5, "ulrssm_mm": 1e-2,
       "Z": 5e-3}

# columns: (key, label, family, ours)
OURS = [(f"{m}|{r}", f"nostro {m.split('_')[1]}, {lab}", "nostro", True)
        for m in CKPT for r, lab in (("form", "d_F uncalibrated"), ("form_cal", "d_F cal."), ("shape", "d_P"))]
COMPETITORS = [("icp|mm", "ICP + Chamfer in mm", "ICP", False), ("icp|cs", "ICP + Chamfer cs", "ICP", False),
               ("now_metrical|mm", "NoW metrical (detector)", "NoW", False),
               ("now_original|mm", "NoW original (detector)", "NoW", False),
               ("ulrssm|pair_fr", "ULRSSM faces_xyz per pair, mm", "ULRSSM", False),
               ("ulrssm|pair_sr", "ULRSSM faces_xyz per pair, cs", "ULRSSM", False),
               ("gw|fr", f"GW {GW_CFG.replace('|', '_')}, mm", "GW", False),
               ("gw|sr", f"GW {GW_CFG.replace('|', '_')}, cs", "GW", False)]
COLUMNS = OURS + COMPETITORS
METRICS = ("rank1", "mAP", "AUC", "EER")
MARK = "<!-- da qui in giu': scritto a mano, conservato da ei.py eval -->"
_ST: dict = {}


# ------------------------------------------------------------------------------------------ shared

def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def spec_path(s: str) -> Path:
    return EVID / f"spec_{s}.json"


def items(s: str) -> list[tuple[str, str, Path]]:
    """(view_id, sequence, patch) in the order of the views from spec: sorted subjects x sequences of the spec."""
    sp = json.loads(spec_path(s).read_text())
    d = REPO / sp["dir"]
    return [(x, t, d / f"{x}_GTready_{t}.npz") for x in sorted(sp["subjects"]) for t in sp["topologies"]]


def raw_of(s: str) -> list[Path]:
    """Raw scan of every element of ``items``."""
    sp = json.loads(spec_path(s).read_text())
    inv = {fc.view_id(x): x for x in sp["famos_subjects"]}
    return [fc.scan_path(inv[v], t, int(sp["frames"][v][t])) for v, t, _ in items(s)]


def pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """All the pairs i < j (same person included): the same for all the methods."""
    return np.triu_indices(n, 1)


def dist_path(s: str, method: str) -> Path:
    return DATA / s / "dist" / f"{method}.npz"


def save_dist(s: str, method: str, readings: dict, extra: dict) -> None:
    it = items(s)
    iu, ju = pairs(len(it))
    for k, v in readings.items():
        if len(v) != len(iu):
            raise SystemExit(f"{method}|{k}: {len(v)} values for {len(iu)} pairs")
    atomic_savez(dist_path(s, method), names=np.asarray([p.stem for _, _, p in it]), i=iu, j=ju,
                 **{f"D_{k}": np.asarray(v, np.float64) for k, v in readings.items()})
    atomic_json(EVID / "controls" / f"{method}.json", {"method": method, "set": s, "n_meshes": len(it),
                                                       "n_pairs": len(iu), **extra, **stamp()})
    print(f"[ei] {method}: {len(iu)} pairs, readings {list(readings)} -> {dist_path(s, method)}", flush=True)


def maxdiff(x, y) -> dict:
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[ok] - y[ok])
    return {"n": int(ok.sum()), "nan": int((~ok).sum()), "max_abs": float(d.max()) if len(d) else None,
            "median_abs": float(np.median(d)) if len(d) else None,
            "p95_abs": float(np.percentile(d, 95)) if len(d) else None, "equal": int((d == 0).sum())}


def scalars(s: str) -> dict:
    """{relative path -> {cs, ...}} of ``blmm.mesh_scalars`` on the patches in mm (cache ``<DATA>/<set>/scalars.npz``,
    format of blmm_scalars.py): the same centroid size for ICP cs, ULRSSM cs and GW cs."""
    import blmm
    p = DATA / s / "scalars.npz"
    if not p.exists():
        it = items(s)
        res = []
        for _, _, q in it:
            V, F = blmm.load_raw(q)
            res.append(blmm.mesh_scalars(V, F))
        arr = {k: np.asarray([r[k] for r in res]) for k in res[0]}
        atomic_savez(p, paths=np.asarray([blmm.rel(q) for _, _, q in it]), **arr)
    with np.load(p) as z:
        cols = [c for c in z.files if c != "paths"]
        return {str(q): {c: float(z[c][k]) for c in cols} for k, q in enumerate(z["paths"])}


# ------------------------------------------------------------------------------------------ selection

def scan_pool() -> dict:
    """{TEST subject: {sequence: [frames with a scan on disk]}}."""
    split = fc.load_split()
    out = {}
    for s in split["test"]:
        out[s] = {sd.name: [f for f, _ in fc.frames_of(sd, "obj")]
                  for sd in sorted(p for p in (fc.SCAN_DIR / s).iterdir() if p.is_dir())}
        out[s] = {q: f for q, f in out[s].items() if f}
    return out


def pick_frame(subject: str, seq: str, frames: list[int]) -> int:
    rng = np.random.default_rng([SEED, fc.subject_num(subject), zlib.crc32(seq.encode())])
    return int(sorted(frames)[int(rng.integers(len(frames)))])


def select(_a) -> None:
    import blmm
    split = fc.load_split()
    pool = scan_pool()
    common = sorted(set.intersection(*(set(v) for v in pool.values())))
    seqs = sorted(np.random.default_rng(SEED).choice(common, K_SEQ, replace=False).tolist())
    rest = sorted(set(common) - set(seqs))
    pilot = sorted(np.random.default_rng([SEED, 1]).choice(rest, N_PILOT_SEQ, replace=False).tolist())
    prm = blmm.params()["domains"]["famos"]
    sel = {"rule": "sequences: rng(SEED).choice(sequences common to all the 15 subjects, K_SEQ, without replacement), the "
                   "same for all; frame: rng([SEED, number of the subject, crc32(sequence)]) among the scans on "
                   "disk of the sequence (pool of famos_test_view.py); pilot: rng([SEED, 1]).choice(common sequences "
                   "not selected, N_PILOT_SEQ)",
           "seed": SEED, "k_seq": K_SEQ, "n_pilot_seq": N_PILOT_SEQ, "subjects": split["test"],
           "subjects_excluded": [], "common_sequences": common,
           "sequences_not_common": {s: sorted(set(pool[s]) ^ set(common)) for s in split["test"]
                                    if set(pool[s]) != set(common)},
           "pool_frames_per_sequence": {str(k): int(v) for k, v in zip(*np.unique(
               [len(f) for s in pool for f in pool[s].values()], return_counts=True))}}
    for st, qq in (("eval", seqs), ("pilot", pilot)):
        frames = {fc.view_id(s): {q: pick_frame(s, q, pool[s][q]) for q in qq} for s in split["test"]}
        sel[st] = {"sequences": qq, "frames": frames, "n_scans": len(qq) * len(split["test"])}
        spec = {"name": VNAME[st], "set": st, "dir": str((DATA / st / "npz").relative_to(REPO)),
                "subjects": sorted(frames), "topologies": qq, "famos_subjects": split["test"], "frames": frames,
                "frame": {"u": 1.0, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]},
                "L": float(prm["L"]), "cs_ref": float(prm["cs_ref"]),
                "note": "NoW patch in mm from the raw FaMoS TEST scans (experiments/external_famos_id/ei.py); L and cs_ref = "
                        "famos domain of the matrix (baselines_mm/params.json)"}
        atomic_json(spec_path(st), spec)
    if set(seqs) & set(pilot):
        raise SystemExit("pilot and evaluation with sequences in common")
    atomic_json(EVID / "selection.json", {**sel, **stamp()})
    print(f"[ei] select: {len(common)} common sequences, evaluated {seqs}, pilot {pilot}", flush=True)


# ------------------------------------------------------------------------------------------ preparation

def backproject(V: np.ndarray, F: np.ndarray, cam: dict, P2: np.ndarray,
                front_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """68 2D points -> 3D with the camera ray on the first hit point; missed ray: the nearest hit pixel.
    The lines of the ``det`` condition of ``pr_noise._prep_task`` (check ``backproject_vs_pr_noise``).

    ``front_only`` (RAW scans only, step 1; rule fixed on the pilot): a hit on a triangle seen from the
    back counts as a missed ray. The raw scans have holes (canthi, nostrils): the ray enters and hits the inside of the
    back of the head, 190 mm behind. The direction of the
    back is fixed per scan from the majority of the hit pixels (the front is the majority), so it does not depend
    on the orientation of the faces of the file; the fallback is the nearest pixel with a hit seen from the front."""
    import pr_noise as prn
    scene = prn.scene_of(V, F)
    r = prn.cast(scene, cam, P2[:, :2])
    miss = ~r["hit"]
    rf = full = None
    if front_only:
        yy, xx = np.mgrid[0:prn.IMG, 0:prn.IMG]
        full = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
        rf = prn.cast(scene, cam, full)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        dot = lambda c: (fn[np.where(c["hit"], c["tri"], 0)] * c["d"]).sum(1)  # noqa: E731
        df = dot(rf)[rf["hit"]]
        sgn = 1.0 if (df < 0).sum() >= (df > 0).sum() else -1.0
        rf["hit"] = rf["hit"] & (sgn * dot(rf) < 0)
        miss = miss | (sgn * dot(r) >= 0)
    L = cam["o"] + r["d"] * np.where(miss, 0.0, r["t"])[:, None]
    if miss.any():
        if rf is None:
            yy, xx = np.mgrid[0:prn.IMG, 0:prn.IMG]
            full = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
            rf = prn.cast(scene, cam, full)
        hp = full[rf["hit"]]
        j = np.linalg.norm(hp[None] - P2[miss, None, :2], axis=2).argmin(1)
        jj = np.flatnonzero(rf["hit"])[j]
        L[miss] = cam["o"] + rf["d"][jj] * rf["t"][jj][:, None]
    return L, miss


def _render_task(task) -> tuple:
    import pr_noise as prn
    from PIL import Image
    k, path, kind, out = task
    if kind == "raw":
        V, F = fc.read_obj(path)
    else:
        with np.load(path) as z:
            V, F = np.asarray(z["V"], np.float64), np.asarray(z["F"], np.int64)
    img, cam, box = prn.render_mesh(V, F)
    Image.fromarray(img).save(out / f"{k:04d}.png")
    return k, cam["o"], cam["f"], box


def render(s: str, kind: str, workers: int) -> None:
    """Frontal renders (``pr_noise.render_mesh``) in the format of ``pr_noise_detect.py --dir``."""
    import pr_noise as prn
    t0 = time.time()
    paths = raw_of(s) if kind == "raw" else [p for _, _, p in items(s)]
    out = DATA / s / f"{kind}_det"
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(workers) as pool:
        res = sorted(pool.map(_render_task, [(k, p, kind, out) for k, p in enumerate(paths)], chunksize=1),
                     key=lambda r: r[0])
    atomic_savez(out / "cams.npz", o=np.stack([r[1] for r in res]), f=np.asarray([r[2] for r in res]),
                 box=np.stack([r[3] for r in res]), paths=np.asarray([str(p) for p in paths]), img=prn.IMG)
    print(f"[ei] render {kind} {s}: {len(res)} images in {out}, {time.time() - t0:.0f}s", flush=True)


def det_of(s: str, kind: str) -> dict:
    d = DATA / s / f"{kind}_det"
    with np.load(d / "cams.npz") as z, np.load(d / "lmk2d.npz") as y:
        out = {"o": z["o"], "f": z["f"], "paths": z["paths"].astype(str), "P": y["P"], "fallback": y["fallback"],
               "det_score": y["det_score"], "n_faces": y["n_faces"]}
    want = [str(p) for p in (raw_of(s) if kind == "raw" else [p for _, _, p in items(s)])]
    if list(out["paths"]) != want:
        raise SystemExit(f"{s} {kind}: renders with meshes different from the selection")
    return out


def _cap_init() -> None:
    import resource
    cap = MEM_CAP_GB * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def _patch_task(k: int) -> dict:
    try:
        return _patch(k)
    except Exception as exc:  # noqa: BLE001  (the scan stays out for ALL the methods, declared)
        return {"k": k, "error": f"{type(exc).__name__}: {exc}"}


def _patch(k: int) -> dict:
    import famos_test_view as ftv
    import now_common
    import now_prepare_meshes as nowprep
    dt, it, raw = _ST["det"], _ST["items"][k], _ST["raw"][k]
    V, F = fc.read_obj(raw)
    L68, miss = backproject(V, F, {"o": dt["o"][k], "f": float(dt["f"][k])}, dt["P"][k], front_only=True)
    L7 = L68[list(now_common.LMK7_IBUG)]
    Vd, Fd, row, n_flip = ftv.canonical_patch(V, F, L7, _ST["template"], now_common.TARGET_FACES)
    Vmm = Vd / row["scale_to_mm"]                         # the similarity on the template made rigid: mm
    nowprep.mo.save_variant(Vmm, Fd, it[2])
    return {"k": k, "name": it[2].stem, "view_id": it[0], "seq": it[1], "frame": int(raw.stem.split(".")[-1]),
            "n_vertices_raw": int(len(V)), "n_faces_reoriented": n_flip, "raw_det_score": float(dt["det_score"][k]),
            "raw_det_fallback": bool(dt["fallback"][k]), "raw_n_faces": int(dt["n_faces"][k]),
            "raw_rays_missed": int(miss.sum()), "crop_radius_mm": row["crop_radius_mm"] / row["scale_to_mm"], **row}


def patch(s: str, workers: int) -> None:
    import now_common
    t0 = time.time()
    it = items(s)
    (DATA / s / "npz").mkdir(parents=True, exist_ok=True)
    for stale in (DATA / s / "npz").glob("*.npz"):
        stale.unlink()
    template = np.asarray(json.loads(now_common.template_path().read_text())["landmarks_mm"], dtype=np.float64)
    _ST.update(det=det_of(s, "raw"), items=it, raw=raw_of(s), template=template)
    with mp.get_context("fork").Pool(workers, initializer=_cap_init) as pool:
        res = sorted(pool.map(_patch_task, range(len(it)), chunksize=1), key=lambda r: r["k"])
    errors = [f"{it[r['k']][0]}/{it[r['k']][1]}: {r['error']}" for r in res if "error" in r]
    rows = [r for r in res if "error" not in r]
    fields = list(rows[0]) if rows else ["k"]
    with open(DATA / s / "patch_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    atomic_json(DATA / s / "patch_errors.json", {"errors": errors, **stamp()})
    print(f"[ei] patch {s}: {len(rows)}/{len(it)} patches, errors {len(errors)} {errors[:3]}, {time.time() - t0:.0f}s",
          flush=True)


def _lmk_task(k: int) -> tuple:
    dt = _ST["det"]
    with np.load(_ST["items"][k][2]) as z:
        V, F = np.asarray(z["V"], np.float64), np.asarray(z["F"], np.int64)
    L68, miss = backproject(V, F, {"o": dt["o"][k], "f": float(dt["f"][k])}, dt["P"][k])
    return k, L68, miss


def lmk(s: str, workers: int) -> None:
    """68 landmarks detected on the patch (the landmarks of the NoW protocols) and check of the back-projection."""
    t0 = time.time()
    it = items(s)
    dt = det_of(s, "patch")
    _ST.update(det=dt, items=it)
    with mp.get_context("fork").Pool(workers) as pool:
        res = sorted(pool.map(_lmk_task, range(len(it)), chunksize=1), key=lambda r: r[0])
    atomic_savez(DATA / s / "lmk.npz", L68=np.stack([r[1] for r in res]), miss=np.stack([r[2] for r in res]),
                 fallback=dt["fallback"], det_score=dt["det_score"], n_faces=dt["n_faces"],
                 names=np.asarray([p.stem for _, _, p in it]))
    print(f"[ei] lmk {s}: {len(res)} patches, detector fallbacks {int(dt['fallback'].sum())}, missed rays "
          f"{int(sum(r[2].sum() for r in res))}, {time.time() - t0:.0f}s", flush=True)
    scalars(s)                                            # centroid size of the patches: ICP cs, ULRSSM cs, GW cs
    if s == "eval":
        check_backproject()


def check_backproject(n: int = 8) -> None:
    """Back-projection and render against those of the matrix: the first n HIFI3D meshes of the det condition."""
    import pr_common as pc
    import pr_noise as prn
    from PIL import Image
    v = pc.view("hifi3d")
    d = prn.NWORK / "det" / "hifi3d"
    with np.load(d / "cams.npz") as z, np.load(d / "lmk2d.npz") as y, \
            np.load(prn.prep_path("hifi3d", "det"), allow_pickle=True) as q:
        o, f, P, ref = z["o"], z["f"], y["P"], q["L68"]
    got, px = [], 0
    for k in range(n):
        V, F, _ = pc.mm_mesh(v, v["items"][k][2])
        got.append(backproject(V, F, {"o": o[k], "f": float(f[k])}, P[k])[0])
        img = prn.render_mesh(V, F)[0]
        px = max(px, int((img != np.asarray(Image.open(d / f"{k:04d}.png"))).any(-1).sum()))
    ck = {"backproject_vs_pr_noise_hifi3d_mm": maxdiff(np.stack(got), ref[:n]), "render_px_different": px,
          "tol": {k: TOL[k] for k in ("backproject_mm", "render_px")}}
    ck["ok"] = bool(ck["backproject_vs_pr_noise_hifi3d_mm"]["max_abs"] <= TOL["backproject_mm"]
                    and px <= TOL["render_px"])
    atomic_json(EVID / "controls" / "backproject.json", {**ck, **stamp()})
    print(f"[ei] back-projection and render check: {json.dumps(ck)}", flush=True)


def prep_report(s: str) -> None:
    """Summary of the preparation (detector, crop): only quality checks, no distance."""
    rows = list(csv.DictReader(open(DATA / s / "patch_rows.csv")))
    err = json.loads((DATA / s / "patch_errors.json").read_text())["errors"]
    n = len(items(s))

    def st(key, sel=lambda r: True):
        x = np.asarray([float(r[key]) for r in rows if sel(r)], float)
        if not len(x):
            return None
        return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "min": float(x.min()),
                "max": float(x.max())}

    out = {"set": s, "n_scans": n, "n_patches": len(rows), "errors": err,
           "raw_detector": {"fallback": sum(r["raw_det_fallback"] == "True" for r in rows),
                            "n_faces_not_1": sum(int(r["raw_n_faces"]) != 1 for r in rows),
                            "det_score": st("raw_det_score"), "rays_missed_total": sum(int(r["raw_rays_missed"])
                                                                                       for r in rows)},
           "lmk7_residual_to_template_mm": st("lmk_residual_mm"), "scale_to_mm": st("scale_to_mm"),
           "crop_radius_mm": st("crop_radius_mm"), "n_vertices": st("n_vertices"), "n_faces": st("n_faces"),
           "n_folds": st("n_folds"), "outward_area": st("outward_area"),
           "meshes_reoriented_before_decimation": sum(int(r["n_faces_reoriented"]) > 0 for r in rows)}
    if (DATA / s / "lmk.npz").exists():
        with np.load(DATA / s / "lmk.npz") as z:
            out["patch_detector"] = {"fallback": int(z["fallback"].sum()), "n_faces_not_1": int((z["n_faces"] != 1).sum()),
                                     "det_score_median": float(np.median(z["det_score"])),
                                     "det_score_min": float(z["det_score"].min()), "rays_missed_total": int(z["miss"].sum())}
    atomic_json(EVID / f"prep_{s}.json", {**out, **stamp()})
    print(json.dumps(out, indent=1), flush=True)


# ------------------------------------------------------------------------------------------ ours (GPU)

def embed(a) -> None:
    """Latents [s, u] of a checkpoint (inside ``eval_v3.py``: hooks of the model and of the scale table) on the patches
    of the set and, as a check, on the 15 gallery scans of FaMoS TEST against the latents of the matrix."""
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(EXPERIMENTS / "recon"))
    from ws3b_latent import build_v1_model, encode
    if not torch.cuda.is_available():
        raise SystemExit("embed: the GPU is needed")
    if Path(a.checkpoint).resolve() != CKPT[a.model].resolve():
        raise SystemExit(f"embed: checkpoint different from that of {a.model}")
    device = torch.device("cuda")
    model = build_v1_model(Path(a.checkpoint), "", device)
    out_root = DATA / a.set / "emb"
    names = [p.stem for _, _, p in items(a.set)]
    z = encode(model, a.set, DATA / a.set / "ops", names,
               device, SimpleNamespace(out_root=out_root, metric=f"latent_{a.model}", overwrite=True))
    Z = np.stack([z[n] for n in names]).astype(np.float64)
    if Z.shape[1] != 257:
        raise SystemExit("the latents [s, u] are needed: FORMA_V3_FACTORIZED_OUT=full")
    ck = {"gpu": torch.cuda.get_device_name(0), "Z_finite": bool(np.isfinite(Z).all())}
    gal = [r["name"] for r in fc_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    zc = encode(model, "check", DATA / "check" / "ops", gal, device,
                SimpleNamespace(out_root=out_root, metric=f"latent_{a.model}", overwrite=True))
    with np.load(fc.OUT_ROOT / "eval" / "embeddings" / f"latent_{EMB_REF[a.model]}_test_view.npz") as r:
        ck["Z_galleria_famos_vs_matrice"] = maxdiff(np.stack([zc[n] for n in gal]), np.stack([r[n] for n in gal]))
    ck["tol_Z"] = TOL["Z"]
    ck["ok"] = bool(ck["Z_galleria_famos_vs_matrice"]["max_abs"] <= TOL["Z"])
    atomic_savez(out_root / f"{a.model}.npz", Z=Z, names=np.asarray(names))
    atomic_json(EVID / "controls" / f"embed_{a.model}.json", {**ck, "checkpoint": str(CKPT[a.model].relative_to(REPO)),
                                                              **stamp()})
    print(f"[ei] embed {a.model}: {Z.shape}, check {json.dumps(ck)}", flush=True)


def fc_manifest() -> list[dict]:
    with open(fc.VIEW_DIR / "manifest.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def check_links() -> None:
    """``<DATA>/check/npz``: links to the 15 gallery scans of FaMoS TEST (operators of the embedding check)."""
    d = DATA / "check" / "npz"
    d.mkdir(parents=True, exist_ok=True)
    for r in fc_manifest():
        if r["kind"] == "scan" and r["role"] == "gallery":
            p = d / f"{r['name']}.npz"
            if not p.exists():
                p.symlink_to(fc.VIEW_DIR / "npz" / f"{r['name']}.npz")
    print(f"[ei] check-links: {len(list(d.glob('*.npz')))} links in {d}", flush=True)


def ours(s: str) -> None:
    """uncal. d_F, cal. d_F and d_P (``fact_paired.distances``) from the latents of ``embed``."""
    sys.path.insert(0, str(REPO / "v3_work" / "trainer" / "tools"))
    import fact_paired as fp
    it = items(s)
    iu, ju = pairs(len(it))
    cal = fp.calibration()
    for m, ck in CKPT.items():
        with np.load(DATA / s / "emb" / f"{m}.npz") as z:
            if list(z["names"].astype(str)) != [p.stem for _, _, p in it]:
                raise SystemExit(f"{m}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        d = fp.distances(Z, iu, ju, ck, cal[m])
        save_dist(s, m, {k: d[k] for k in ("form", "form_cal", "shape")},
                  {"c": cal[m][0], "checkpoint": str(ck.relative_to(REPO)), "calibration": str(fp.CALIB.relative_to(REPO))})


# ------------------------------------------------------------------------------------------ ICP (blmm)

def inject_view(s: str) -> str:
    """Entry of ``blmm.VIEWS`` for the set (domain ``famos``: L and CS_ref of the matrix; frame of the spec, identity;
    scalars in ``<DATA>/<set>/scalars.npz``)."""
    import blmm
    sp = json.loads(spec_path(s).read_text())
    name = sp["name"]
    blmm.VIEWS[name] = {"dir": REPO / sp["dir"], "domain": "famos", "gt": None, "template_dir": None, "fb_root": None,
                        "template_ref": None, "out": DATA / s,
                        "spec": {"path": str(spec_path(s)), "subjects": sp["subjects"], "template_subjects": [],
                                 "frame": sp["frame"], "ref": "evaluated", "neutral": False}}
    scalars(s)
    return name


def icp(s: str, workers: int, chunk: int = 16) -> None:
    import blmm
    import blmm_pairs as bpp
    vname = inject_view(s)
    prm = blmm.params()
    it = items(s)
    names = [p.stem for _, _, p in it]
    iu, ju = pairs(len(it))
    out, ck, nerr = {}, {}, {}
    for mode in ("mm", "cs"):
        t0 = time.time()
        bpp._C.clear()
        for _, _, p in it:
            bpp._C[p.stem] = blmm.work_coords(vname, mode, p, prm)
        task = [(names[i], names[j], blmm.mesh_seed(names[i], names[j])) for i, j in zip(iu, ju)]
        with mp.get_context("fork").Pool(workers) as pool:
            vals, sec, errors = bpp.run_items(pool, task, mode, "fast", chunk)
        out[mode] = vals["rigid_icp_chamfer"] * blmm.unit(vname, mode, prm)
        nerr[mode] = {"n": len(errors), "first": errors[:5], "s_per_pair_median": float(np.median(sec))}
        ck[f"famos_galleria_{mode}"] = check_icp(mode, prm)
        print(f"[ei] icp {mode}: {len(task)} pairs in {time.time() - t0:.0f}s, failed {len(errors)}", flush=True)
    ok = all(c["max_abs"] <= TOL["icp_mm"] for c in ck.values())
    save_dist(s, "icp", out, {"errors": nerr, "checks": ck, "tol_mm": TOL["icp_mm"], "ok": ok,
                              "L_mm": prm["domains"]["famos"]["L"], "cs_ref_mm": prm["domains"]["famos"]["cs_ref"]})


def check_icp(mode: str, prm: dict, n: int = 12) -> dict:
    """``rigid_icp_chamfer`` of the first n scan peak rows of FaMoS TEST against the 15 gallery scans, redone
    with the rule of blmm_pairs.famos, against ``baselines_mm/famos/<mode>/fast_0of1.npz``."""
    import blmm
    import blmm_pairs as bpp
    rows, gal = bpp.famos_gallery()
    names = [r["name"] for r in rows]
    q = [k for k, r in enumerate(rows) if r["kind"] == "scan" and r["role"] == "peak"][:n]
    gs = [g for g in gal if rows[g]["kind"] == "scan"]
    C = {names[k]: blmm.work_coords("famos", mode, blmm.VIEWS["famos"]["dir"] / f"{names[k]}.npz", prm)
         for k in set(q) | set(gs)}
    got = [blmm.pair_metrics(C[names[a]], C[names[g]], blmm.mesh_seed(names[a], names[g]), mode, "fast")
           ["rigid_icp_chamfer"] * blmm.unit("famos", mode, prm) for a in q for g in gs]
    with np.load(blmm.OUT_ROOT / "famos" / mode / "fast_0of1.npz") as z:
        col = {str(x): c for c, x in enumerate(z["gallery"])}
        pos = {int(r): k for k, r in enumerate(z["rows"])}
        ref = [z["rigid_icp_chamfer"][pos[a], col[names[g]]] for a in q for g in gs]
    return maxdiff(got, ref)


# ------------------------------------------------------------------------------------------ NoW (protocols)

def now_data(v: dict, L68: np.ndarray) -> dict:
    """Meshes in mm and NoW crops from the given landmarks (the steps of ``pr_run.load`` for the two NoW, ``--now-opt`` 0)."""
    import pr_common as pc
    import pr_metrics as pm
    import pr_run as prr
    mesh, crop = [], []
    for k, (_, _, p) in enumerate(v["items"]):
        V, F, _ = pc.mm_mesh(v, p)
        mesh.append((V, F))
        crop.append(pm.crop(V, L68[k][list(pc.LMK7)], prr.NOW_R))
    return {"mesh": mesh, "L7": L68[:, list(pc.LMK7)], "now_crop": crop, "now_opt": [None] * len(mesh)}


def _now_task(a: int) -> tuple:
    import pr_metrics as pm
    import pr_run as prr
    D, bs = _ST["D"], _ST["partners"][a]
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    return a, bs, [prr.one_pair(surf, a, int(b), ("now_original", "now_metrical"), D) for b in bs]


def now_ordered(D: dict, partners: list, workers: int) -> dict:
    """{(a, b): row of ``pr_run.one_pair``} for all the requested ordered pairs."""
    _ST.update(D=D, partners=partners)
    out = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for a, bs, rows in pool.imap_unordered(_now_task, [a for a in range(len(partners)) if len(partners[a])]):
            for b, r in zip(bs, rows):
                out[(a, int(b))] = r
    return out


def now(s: str, workers: int) -> None:
    import pr_common as pc
    t0 = time.time()
    v = pc.view(VNAME[s], spec_path(s))
    if [(x, t) for x, t, _ in v["items"]] != [(x, t) for x, t, _ in items(s)]:
        raise SystemExit("now: view different from the selection")
    with np.load(DATA / s / "lmk.npz") as z:
        L68 = np.asarray(z["L68"], np.float64)
    D = now_data(v, L68)
    n = len(v["items"])
    iu, ju = pairs(n)
    E = now_ordered(D, [np.asarray([b for b in range(n) if b != a]) for a in range(n)], workers)
    out, err = {}, {}
    for m in ("now_original", "now_metrical"):
        e1 = np.asarray([E[(a, b)][m] for a, b in zip(iu, ju)])
        e2 = np.asarray([E[(b, a)][m] for a, b in zip(iu, ju)])
        out[f"{m}_mm"] = (e1 + e2) / 2
        msgs = [r[f"{m}|error"] for r in E.values() if r[f"{m}|error"]]
        err[m] = {"ordered_failed": len(msgs), "first": msgs[:5],
                  "reflections": int(sum(r.get(f"{m}|reflection", 0) for r in E.values()))}
    ck = check_now(workers)
    ok = all(c["max_abs"] <= TOL["now_mm"] for c in ck.values())
    for m in ("now_original", "now_metrical"):
        save_dist(s, m, {"mm": out[f"{m}_mm"]}, {"errors": err[m], "checks": ck, "tol_mm": TOL["now_mm"], "ok": ok,
                                                 "landmarks": "detector on the patch (lmk.npz)",
                                                 "seconds_total": time.time() - t0})


def check_now(workers: int, n_pairs: int = 12) -> dict:
    """The first pairs of the 15 gallery scans of FaMoS TEST with the exact landmarks of the prep of the matrix,
    rebuilt with ``now_data`` (mean of the two directions), against ``competitors_new/<method>/famos.npz``."""
    import pr_common as pc
    v = pc.view("famos")
    pr = pc.read_prep("famos")
    if list(zip(pr["subjects"].astype(str), pr["topologies"].astype(str))) != [(x, t) for x, t, _ in v["items"]]:
        raise SystemExit("check_now: prep of the matrix with meshes different from the famos view")
    D = now_data(v, np.asarray(pr["L68"], np.float64))
    i, j = pc.pairs(v["items"])
    i, j = i[:n_pairs], j[:n_pairs]
    partners = [[] for _ in v["items"]]
    for a, b in zip(i, j):
        partners[a].append(b)
        partners[b].append(a)
    E = now_ordered(D, [np.asarray(sorted(p), np.int64) for p in partners], workers)
    ck = {}
    for m in ("now_original", "now_metrical"):
        got = [(E[(a, b)][m] + E[(b, a)][m]) / 2 for a, b in zip(i, j)]
        with np.load(pc.PLUGIN_ROOT / m / "famos.npz") as z:
            ref = [z["D_mm"][a, b] for a, b in zip(i, j)]
        ck[f"{m}_famos_galleria"] = maxdiff(got, ref)
    return ck


# ------------------------------------------------------------------------------------------ ULRSSM (GPU)

def ulr_feats(v: dict, cache: Path, net, device, workers: int) -> tuple[dict, dict]:
    import ulr_eval as UE
    cache.mkdir(parents=True, exist_ok=True)              # get_operators wants the folder to exist
    UE._P.update(view=v, cache=str(cache))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(UE._prep, range(len(v["items"])), chunksize=1)
    fail = {k: r for k, r in res if not isinstance(r, dict)}
    G = {k: UE.on_gpu(net, r, str(cache), v["cs_ref"], device) for k, r in res if isinstance(r, dict)}
    return G, fail


def ulrssm(s: str, workers: int) -> None:
    import torch
    sys.path.insert(0, str(ULR))
    import ulr_eval as UE
    U = UE.U
    t0 = time.time()
    device = torch.device("cuda")
    cache = DATA / s / "ulr_cache"
    cache.mkdir(parents=True, exist_ok=True)
    net, input_type = U.load_net(ULR_CKPT, device, str(cache))
    v = U.view(VNAME[s], spec_path(s))
    v["scalars"] = scalars(s)
    if [(x, t) for x, t, _ in v["items"]] != [(x, t) for x, t, _ in items(s)]:
        raise SystemExit("ulrssm: view different from the selection")
    G, fail = ulr_feats(v, cache, net, device, workers)
    iu, ju = pairs(len(v["items"]))
    fr, sr = np.full(len(iu), np.nan), np.full(len(iu), np.nan)
    for q, (a, b) in enumerate(zip(iu, ju)):
        if a in G and b in G:
            fr[q], sr[q] = U.pair_rms(G[a], G[b])[:2]
    # check: the 105 pairs of the 15 gallery scans of FaMoS TEST against the faces_xyz plug-in
    vf = U.view("famos")
    Gf, ff = ulr_feats(vf, DATA / "check" / "ulr_cache", net, device, workers)
    if ff:
        raise SystemExit(f"ulrssm: check, FaMoS TEST meshes failed: {ff}")
    i, j = U.pairs(vf["items"])
    got = np.asarray([U.pair_rms(Gf[a], Gf[b])[:2] for a, b in zip(i, j)])
    with np.load(U.OUT / "faces_xyz" / "famos.npz") as z:
        ck = {"pair_fr_famos_galleria": maxdiff(got[:, 0], z["D_pair_fr"][i, j]),
              "pair_sr_famos_galleria": maxdiff(got[:, 1], z["D_pair_sr"][i, j])}
    ok = all(c["max_abs"] <= TOL["ulrssm_mm"] for c in ck.values())
    save_dist(s, "ulrssm", {"pair_fr": fr, "pair_sr": sr},
              {"failed_meshes": {str(k): x for k, x in fail.items()}, "input_type": input_type,
               "checkpoint": str(ULR_CKPT.relative_to(REPO)), "gpu": torch.cuda.get_device_name(0),
               "checks": ck, "tol_mm": TOL["ulrssm_mm"], "ok": ok, "seconds": time.time() - t0})


# ------------------------------------------------------------------------------------------ GW

def gw(s: str, workers: int) -> None:
    sys.path.insert(0, str(GP))
    import blmm
    import gp_gw as G
    t0 = time.time()
    choice = json.loads((G.GW / "pilot_choice.json").read_text())["config"]
    if choice != GW_CFG:
        raise SystemExit(f"gw: declared configuration {choice}, expected {GW_CFG}")
    G.WORK = DATA / s / "gw"                              # measures of the set outside the folders of the matrix
    vname = VNAME[s]
    G.run_prep(vname, spec_path(s), workers, False)
    P = G.load_prep(vname)
    if [(str(x), str(t)) for x, t in zip(P["subjects"], P["topologies"])] != [(x, t) for x, t, _ in items(s)]:
        raise SystemExit("gw: measures with meshes different from the selection")
    sc = scalars(s)
    cs_mesh = np.asarray([sc[blmm.rel(p)]["cs"] for _, _, p in items(s)])
    iu, ju = pairs(len(P["subjects"]))
    Dv, sec = G.solve_pairs(P, iu, ju, [GW_CFG], workers)
    # check: pairs of the 15 gallery scans of FaMoS TEST with the measures of the matrix
    G.WORK = G.gc.WORK
    Pf = G.load_prep("famos")
    i, j = G.gc.pairs(G.items_of(Pf))
    Df, _ = G.solve_pairs(Pf, i[:12], j[:12], [GW_CFG], workers)
    with np.load(G.gc.out_npz("gw", G.tag(GW_CFG), "famos")) as z:
        ck = {f"{m}_famos_galleria": maxdiff(Df[:, 0, k], z[f"D_{m}"][i[:12], j[:12]]) for k, m in enumerate(G.gc.MODES)}
    ok = all(c["max_abs"] <= TOL["gw_mm"] for c in ck.values())
    save_dist(s, "gw", {m: Dv[:, 0, k] for k, m in enumerate(G.gc.MODES)},
              {"config": GW_CFG, "nan": int(np.isnan(Dv).sum()), "s_per_solve_median": float(np.nanmedian(sec)),
               "cs_vs_scalars_max_abs": float(np.nanmax(np.abs(P["cs"] - cs_mesh))), "checks": ck,
               "tol_mm": TOL["gw_mm"], "ok": ok, "seconds": time.time() - t0})


# ------------------------------------------------------------------------------------------ metrics

def retrieval(D: np.ndarray, subj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query: rank-1 (ties at the minimum: share of same person among the ties) and AP (gallery = all the other
    scans, order by distance, ties by gallery index)."""
    n = len(D)
    r1, ap = np.empty(n), np.empty(n)
    for q in range(n):
        g = np.delete(np.arange(n), q)
        d, gen = D[q, g], subj[g] == subj[q]
        r1[q] = gen[d == d.min()].mean()
        rel = gen[np.lexsort((g, d))]
        prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        ap[q] = prec[rel].mean()
    return r1, ap


def eer(d: np.ndarray, gen: np.ndarray, w: np.ndarray) -> float:
    """Weighted EER: accepted if d <= t; FAR(t) and FRR(t) on the distinct thresholds (plus the point t = -inf), linear
    interpolation between the two operating points where FAR - FRR changes sign."""
    g, i = gen & (w > 0), ~gen & (w > 0)
    t = np.unique(d[g | i])
    rates = []
    for m in (i, g):
        o = np.argsort(d[m], kind="stable")
        cw = np.concatenate([[0.0], np.cumsum(w[m][o])])
        rates.append(cw[np.searchsorted(d[m][o], t, side="right")] / cw[-1])
    far = np.concatenate([[0.0], rates[0]])
    frr = np.concatenate([[1.0], 1.0 - rates[1]])
    diff = far - frr
    k = int(np.argmax(diff >= 0))
    a = -diff[k - 1] / (diff[k] - diff[k - 1])
    return float(far[k - 1] + a * (far[k] - far[k - 1]))


def load_columns(s: str) -> tuple[dict, list, dict]:
    """{column: distances on the pairs} (non-finite -> +inf), elements, failures per column."""
    it = items(s)
    names = [p.stem for _, _, p in it]
    cols, failed = {}, {}
    src = {**{f"{m}|{r}": (m, r) for m in CKPT for r in ("form", "form_cal", "shape")},
           "icp|mm": ("icp", "mm"), "icp|cs": ("icp", "cs"), "now_metrical|mm": ("now_metrical", "mm"),
           "now_original|mm": ("now_original", "mm"), "ulrssm|pair_fr": ("ulrssm", "pair_fr"),
           "ulrssm|pair_sr": ("ulrssm", "pair_sr"), "gw|fr": ("gw", "fr"), "gw|sr": ("gw", "sr")}
    iu, ju = pairs(len(it))
    for key, _, _, _ in COLUMNS:
        m, r = src[key]
        with np.load(dist_path(s, m)) as z:
            if list(z["names"].astype(str)) != names or not (np.array_equal(z["i"], iu) and np.array_equal(z["j"], ju)):
                raise SystemExit(f"{key}: different pairs")
            x = np.asarray(z[f"D_{r}"], np.float64)
        failed[key] = int((~np.isfinite(x)).sum())
        cols[key] = np.where(np.isfinite(x), x, np.inf)
    return cols, it, failed


def evaluate(s: str) -> None:
    import famos_eval as fe
    t0 = time.time()
    cols, it, failed = load_columns(s)
    subj_names = sorted({x for x, _, _ in it})
    subj = np.asarray([subj_names.index(x) for x, _, _ in it])
    n, ns = len(it), len(subj_names)
    iu, ju = pairs(n)
    gen = subj[iu] == subj[ju]
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, N_BOOT, BOOT_SEED)])
    R = {}                                                 # column -> metric -> (1 + N_BOOT,)
    for key, *_ in COLUMNS:
        D = np.zeros((n, n))
        D[iu, ju] = D[ju, iu] = cols[key]
        r1, ap = retrieval(D, subj)
        wq = counts[:, subj].astype(np.float64)            # queries resampled over subjects, fixed gallery
        R[key] = {"rank1": (wq @ r1) / wq.sum(1), "mAP": (wq @ ap) / wq.sum(1),
                  "AUC": np.empty(len(counts)), "EER": np.empty(len(counts))}
        for b, c in enumerate(counts):
            w = np.where(gen, c[subj[iu]], c[subj[iu]] * c[subj[ju]]).astype(np.float64)
            R[key]["AUC"][b] = fe.weighted_auc(-cols[key], gen, w)
            R[key]["EER"][b] = eer(cols[key], gen, w)
        print(f"[ei] eval {key}: rank-1 {R[key]['rank1'][0]:.3f}, mAP {R[key]['mAP'][0]:.3f}, "
              f"EER {R[key]['EER'][0]:.3f}, AUC {R[key]['AUC'][0]:.3f}", flush=True)

    def ci(x):
        return tuple(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))

    mrows = []
    for key, label, fam, is_ours in COLUMNS:
        for met in METRICS:
            lo, hi = ci(R[key][met])
            mrows.append({"colonna": key, "metodo": label, "family": fam, "nostro": is_ours, "metrica": met,
                          "valore": float(R[key][met][0]), "ic_lo": lo, "ic_hi": hi, "n_scans": n,
                          "n_soggetti": ns, "n_coppie": len(iu), "n_coppie_same_person": int(gen.sum()),
                          "coppie_non_finite": failed[key], "replicates": N_BOOT, "seme": BOOT_SEED})
    drows = []
    for ko, lo_, _, _ in OURS:
        for kc, lc, _, _ in COMPETITORS:
            for met in METRICS:
                sgn = -1.0 if met == "EER" else 1.0
                d = sgn * (R[ko][met] - R[kc][met])
                lo, hi = ci(d)
                drows.append({"nostro": ko, "nostro_label": lo_, "concorrente": kc, "concorrente_label": lc,
                              "metrica": met, "delta": float(d[0]), "ic_lo": lo, "ic_hi": hi,
                              "direction": "positive = ours better" + (" (EER: competitor - ours)" if sgn < 0 else
                                                                        " (nostro - concorrente)"),
                              "replicates": N_BOOT, "seme": BOOT_SEED})
    EVID.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("metrics.csv", mrows), ("deltas.csv", drows)):
        with open(EVID / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    ctrl = {p.stem: json.loads(p.read_text()) for p in sorted((EVID / "controls").glob("*.json"))}
    summary = {"set": s, "n_scans": n, "n_subjects": ns, "n_pairs": len(iu), "n_genuine": int(gen.sum()),
               "n_impostor": int((~gen).sum()), "coppie_non_finite": failed,
               "controls_ok": {k: c.get("ok") for k, c in ctrl.items()}, "seconds": time.time() - t0, **stamp()}
    atomic_json(EVID / "summary.json", summary)
    write_results(mrows, drows, summary, ctrl)
    print(f"[ei] eval: {n} scans, {ns} subjects, {len(iu)} pairs ({int(gen.sum())} same person), "
          f"{time.time() - t0:.0f}s", flush=True)


def write_results(mrows: list, drows: list, summary: dict, ctrl: dict) -> None:
    sel = json.loads((EVID / "selection.json").read_text())
    prep = json.loads((EVID / "prep_eval.json").read_text())

    def cell(key, met):
        r = next(x for x in mrows if x["colonna"] == key and x["metrica"] == met)
        return f"{r['valore']:.3f} [{r['ic_lo']:.3f}, {r['ic_hi']:.3f}]"

    def dcell(ko, kc, met):
        r = next(x for x in drows if x["nostro"] == ko and x["concorrente"] == kc and x["metrica"] == met)
        return f"{r['delta']:+.3f} [{r['ic_lo']:+.3f}, {r['ic_hi']:+.3f}]"

    L = ["# External validation on FaMoS: identity recognition on raw scans", "",
         "Generated by `experiments/external_famos_id/ei.py eval` (rules in `PROTOCOL.md`, written and committed before the "
         "numbers). DESCRIPTIVE reading: no confirmatory test; the unfavourable results are reported like the others.",
         "", "## Data", "",
         f"- {summary['n_subjects']} FaMoS TEST subjects, {summary['n_scans']} raw scans "
         f"({sel['k_seq']} sequences per subject, the same for all: {', '.join(sel['eval']['sequences'])}), "
         f"{summary['n_pairs']} pairs ({summary['n_genuine']} same person, {summary['n_impostor']} different "
         "persons). No FLAME registration: all topologies different.",
         f"- Shared preparation (detector on frontal render, NoW patch in mm): {prep['n_patches']}/{prep['n_scans']} "
         f"patches, detector fallbacks on the raw scan {prep['raw_detector']['fallback']}, on the patch "
         f"{prep.get('patch_detector', {}).get('fallback', '-')}; details in `prep_eval.json`.",
         f"- 95% percentile CI, {N_BOOT} replicates over subjects (seed {BOOT_SEED}, `famos_eval.bootstrap_counts`); "
         "retrieval: queries resampled over subjects, fixed gallery; verification: weights c_s for the same-person "
         "pairs, c_a c_b for the others.", "",
         "## Metrics per method", "", "value [95% CI]. rank-1, mAP, AUC: higher = better; EER: lower = better.",
         "", "| method | rank-1 | mAP | EER | AUC | non-finite pairs |", "|---|---|---|---|---|---|"]
    for key, label, _, _ in COLUMNS:
        L.append(f"| {label} | {cell(key, 'rank1')} | {cell(key, 'mAP')} | {cell(key, 'EER')} | {cell(key, 'AUC')} | "
                 f"{summary['coppie_non_finite'][key]} |")
    for ko, lo_, _, _ in OURS:
        L += ["", f"## Paired deltas: {lo_} against each competitor", "",
              "positive = ours better (rank-1, mAP, AUC: ours - competitor; EER: competitor - ours); same "
              "replicates.", "", "| competitor | rank-1 | mAP | EER | AUC |", "|---|---|---|---|---|"]
        for kc, lc, _, _ in COMPETITORS:
            L.append(f"| {lc} | {dcell(ko, kc, 'rank1')} | {dcell(ko, kc, 'mAP')} | {dcell(ko, kc, 'EER')} | "
                     f"{dcell(ko, kc, 'AUC')} |")
    L += ["", "## Reproduction checks (against the matrix, FaMoS TEST gallery)", ""]
    for k, c in ctrl.items():
        keep = {x: c[x] for x in ("ok", "checks", "Z_galleria_famos_vs_matrice", "backproject_vs_pr_noise_hifi3d_mm",
                                  "render_px_different") if x in c}
        L.append(f"- `{k}`: `{json.dumps(keep)}`")
    L += ["", "Files: `metrics.csv` (one row per method and metric), `deltas.csv` (all the paired deltas), "
          "`summary.json`, `selection.json`, `prep_eval.json`, `prep_pilot.json`, `controls/`.", ""]
    out = EVID / "results.md"
    tail = out.read_text().split(MARK, 1)[1] if out.exists() and MARK in out.read_text() else "\n"
    out.write_text("\n".join(L) + "\n" + MARK + tail)


# ------------------------------------------------------------------------------------------ main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("select", "render-raw", "patch", "render-patch", "lmk", "prep-report", "check-links",
                                    "embed", "ours", "icp", "now", "ulrssm", "gw", "eval"))
    p.add_argument("--set", default="eval", choices=SETS)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--model", default="", choices=("",) + tuple(CKPT))
    a = p.parse_args()
    if a.step == "select":
        select(a)
    elif a.step in ("render-raw", "render-patch"):
        render(a.set, a.step.split("-")[1], a.workers)
    elif a.step == "patch":
        patch(a.set, a.workers)
    elif a.step == "lmk":
        lmk(a.set, a.workers)
    elif a.step == "prep-report":
        prep_report(a.set)
    elif a.step == "check-links":
        check_links()
    elif a.step == "embed":
        embed(a)
    elif a.step == "ours":
        ours(a.set)
    elif a.step == "icp":
        icp(a.set, a.workers)
    elif a.step == "now":
        now(a.set, a.workers)
    elif a.step == "ulrssm":
        ulrssm(a.set, a.workers)
    elif a.step == "gw":
        gw(a.set, a.workers)
    elif a.step == "eval":
        evaluate(a.set)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Calibration of the d_P scale on the SYNTHETIC held-out of the training (factorized_protocol amendment 4, sec. 1).

    v3_work/trainer/ablations/c3f/calib_heldout.sbatch             (everything: stage, operators, embeddings, calib)
    experiments/run.sh v3_work/trainer/tools/fact_calib.py stage --in-dir <tmp>/in --table <ops>/scale_table.npz
    experiments/run.sh v3_work/trainer/tools/fact_calib.py ckpt <key>    (prints the checkpoint)
    experiments/run.sh v3_work/trainer/tools/fact_calib.py calib
    FORMA_CALIB_CKPT=<ckpt> FORMA_CALIB_OUT=<dir> sbatch v3_work/trainer/slurm/calib_ckpt.sbatch   (any checkpoint)
    experiments/run.sh v3_work/trainer/tools/fact_calib.py calib-ckpt --ckpt <pth> --arm factorized --emb <npz> --out <json>
    v3_work/trainer/ablations/c3f/calib_heldout_bl.sbatch             (amendment 5: stage, ICP and NICP cs, calib-bl)
    experiments/outlineB/run_o3d.sh v3_work/trainer/tools/fact_calib.py bl --in-dir <tmp>/in --table <tmp>/scale_table.npz
    experiments/outlineB/run_o3d.sh v3_work/trainer/tools/fact_calib.py calib-bl

Held-out = ``heldout`` of the split (the same for C3M, split_scale_all.json, and C3F, c3f/split.json: it is verified), 100
subjects per domain (bfm, ict, gnm; ``rng(1234)``), labels down8k, noisy, original, remesh, up60k of the sources
of the C3M spec, RAW geometry (as build_scale_table.py) and scale table area_mm2 = u_d^2 area(raw).
Operators and embeddings as the test domains (areanorm k_eig 128, eval_v3 + zs_embed, FORMA_V3_FACTORIZED_OUT=full).
Pairs: same domain, different subjects, different labels. d_P,model = ||u_i - u_j|| x dp_per_unit
(eval_factorized.dp_from_ckpt), d_P,GT = training GT-SR (c3f/gt_sr.npz, identical crop of gt_sr_bfm_ict_gnm)
x dP_per_unit. c = median(d_P,GT) / median(d_P,model); sensitivity c_LS = sum(g m) / sum(m^2); c per domain.
Output: experiments/runs/evidence/trainer_v3/factorized_calibration.csv (one row per checkpoint with held-out embeddings).
``calib-ckpt``: the same c on ANY checkpoint (e.g. those of the stream, massive run), from the embeddings of the
same held-out (bfm, ict, gnm; slurm/calib_ckpt.sbatch); no test domain. Output: a json with c, c_LS, c per
domain and sha256 of checkpoint and embeddings, to be put in the commit BEFORE evaluating the checkpoint on the tests
(design notes (not included)). Stream checkpoint (``--stream-gt sr``): d_P per unit of ||u|| must coincide with
the unit of the on-the-fly GT (targets.gt_unit), otherwise an error.

Amendment 5 (``bl``, ``calib-bl``): ICP + Chamfer and per-pair NICP in cs mode (``experiments/baselines_mm/blmm.pair_metrics``)
on the SAME meshes and pairs (X = lower index in the order of the names, seed = index of the pair; NICP on 6000 pairs
``rng(1234)``), coordinates of ``blmm.work_coords`` in cs mode with L_d and CS_ref,d of the held-out originals of the domain
(definition of blmm_scalars.py) and E12 frame; d_P = distance x L_d / CS_ref,d (at centroid size 1).
k = median(d_P,GT) / median(d_P,baseline), k_LS as c. Output: factorized_calibration_bl.csv (icp_cs, nicp_cs and
icp_cs_sub, ICP on the subset of the NICP), pairs in factorized/calib_heldout_bl.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
TRAINER = THIS.parent
REPO = TRAINER.parents[1]
for _p in (TRAINER, THIS, REPO / "experiments/data_scale"):
    sys.path.insert(0, str(_p))
sys.path.append(str(REPO / "experiments/baselines_mm"))        # blmm (amendment 5), appended: no shadowed ``common``

EV = REPO / "experiments/runs/evidence/trainer_v3"
RUNS = EV / "ablations/c3f_runs"
C3F = EV / "ablations/c3f"
SPEC = EV / "factorized/c3m/spec.json"                 # sources of all the meshes (BFM, ICT, GNM)
SPLITS = (REPO / "experiments/data_scale/split_scale_all.json", C3F / "split.json")
GT_SR = C3F / "gt_sr.npz"
OUT_EMB = EV / "factorized/calib_heldout"
OUT_CSV = EV / "factorized_calibration.csv"
LABELS = ("down8k", "noisy", "original", "remesh", "up60k")
DOMS = ("bfm", "ict", "gnm")
N_PER_DOM, SEED = 100, 1234
# key -> (run dir, epoch); C3F at the last checkpoint (21,096 steps), C3M at the two evaluated checkpoints
# amendment 5: per-pair ICP and NICP cs on the held-out, k of the compositions
OUT_BL = EV / "factorized/calib_heldout_bl"
OUT_BL_CSV = EV / "factorized_calibration_bl.csv"
OPS_TABLE = REPO / "datasets/V3_OPS_CACHE/heldout_calib/scale_table.npz"   # table of the stage of calib_heldout.sbatch
FRAMES_E12 = REPO / "experiments/runs/evidence/e12/frames.json"
N_NICP = 6000
BL_STEPS = {"fast": "rigid_icp_chamfer", "nicp": "nicp_p2tri"}
CKPTS = {f"{a}_s{s}": (RUNS / (a + ("" if s == 1234 else f"_s{s}")), "072")
         for a in ("factorized", "factorized2", "dual") for s in (1234, 2345)}
CKPTS.update({f"factorizedc3m_e{e}": (EV / "factorized/c3m/runs", e) for e in ("123", "205")})


def checkpoint(key: str) -> Path:
    root, e = CKPTS[key]
    hits = sorted(root.glob(f"v3_*/checkpoints/epoch{e}_ema.pth"))
    if not hits:
        raise SystemExit(f"{key}: no epoch{e}_ema.pth in {root}")
    return hits[0]


def heldout_subjects() -> dict:
    """{domain: chosen subjects} from the held-out (identical in the two splits)."""
    from common import domain_of
    held = [sorted(json.loads(p.read_text())["heldout"]) for p in SPLITS]
    if held[0] != held[1]:
        raise SystemExit(f"held-out different between {SPLITS[0]} and {SPLITS[1]}")
    out = {}
    for d in DOMS:
        ids = sorted(s for s in held[0] if domain_of(s) == d)
        pick = ids if len(ids) <= N_PER_DOM else np.random.default_rng(SEED).choice(ids, N_PER_DOM, replace=False)
        out[d] = sorted(str(s) for s in pick)
    return out


def stage(in_dir: Path, table: Path) -> None:
    """Raw meshes {V, F} in ``in_dir`` (names of the spec) and the scale table (build_scale_table format)."""
    import build_scale_table as bst
    import data_v3 as dv
    import global_v3
    from cache_budget import load_index, read_member
    from common import domain_of, split_name
    subj = heldout_subjects()
    want = {s for v in subj.values() for s in v}
    spec = json.loads(SPEC.read_text())
    sources = dv.collect_sources(spec)
    names = sorted(n for n in sources if split_name(n)[0] in want and split_name(n)[1] in LABELS)
    got = {(split_name(n)[0]) for n in names}
    if got != want:
        raise SystemExit(f"subjects without meshes in the sources: {sorted(want - got)[:5]}")
    tf = {**json.loads(bst.FRAMES.read_text())["domains"], **global_v3.EXTRA_FRAMES}
    idx = load_index(Path(spec["tar_index"]))
    pos = {str(n): i for i, n in enumerate(idx["names"])}
    handles: dict = {}
    in_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for n in names:
            kind, src = sources[n]
            if kind == "tar":
                with np.load(io.BytesIO(read_member(idx, pos[n], handles))) as z:
                    V, F = bst._vf(z)
            else:
                raw, _ = bst.raw_of_view(Path(src))
                with np.load(raw) as z:
                    V, F = bst._vf(z)
            np.savez(in_dir / n, V=V, F=F)
            d = domain_of(split_name(n)[0])
            rows.append((n, d, float(tf[d]["u"]) ** 2 * bst.total_area(V, F), bst.total_area(V, F),
                         float(np.abs(V - V.mean(0)).max())))
    finally:
        for fh in handles.values():
            fh.close()
    table.parent.mkdir(parents=True, exist_ok=True)
    np.savez(table, names=np.asarray([r[0] for r in rows]), domain=np.asarray([r[1] for r in rows]),
             area_mm2=np.asarray([r[2] for r in rows]), area_raw=np.asarray([r[3] for r in rows]),
             maxabs_raw=np.asarray([r[4] for r in rows]), check=np.full(len(rows), np.nan))
    table.with_suffix(".json").write_text(json.dumps(
        {"definition": "fact_calib.py stage: area_mm2 = u_d^2 * area of the raw geometry (build_scale_table.py)",
         "spec": str(SPEC), "labels": LABELS, "seed": SEED, "n_per_domain": N_PER_DOM, "subjects": subj,
         "n_meshes": len(rows), "by_domain": {d: sum(r[1] == d for r in rows) for d in DOMS}}, indent=1) + "\n")
    print(f"[calib] {len(rows)} meshes of {len(want)} subjects in {in_dir}, table {table}", flush=True)


def dp_of(ckpt: Path) -> float:
    """d_P per unit of ||u||: eval_factorized.dp_from_ckpt (GT of --dist_npz / --gt-scale). With the stream (on-the-fly
    GT-SR) u is trained in the unit of --stream-gt-mm or targets.gt_unit("sr"): they must coincide."""
    import eval_factorized as ef
    import torch
    dpu = ef.dp_from_ckpt(ckpt)
    a = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    if a.get("stream"):
        if a.get("stream_gt") != "sr":
            raise SystemExit(f"{ckpt}: stream with --stream-gt {a.get('stream_gt')}, the d_P calibration wants sr")
        sys.path.insert(0, str(REPO / "v3_work/stream"))
        import targets
        unit = float(a.get("stream_gt_mm") or 0.0) or targets.gt_unit("sr")
        if abs(unit / dpu - 1.0) > 1e-6:
            raise SystemExit(f"{ckpt}: d_P per unit {dpu:.8g} from the checkpoint, {unit:.8g} from the stream GT")
    return dpu


def calib_one(key: str, emb: Path, G: np.ndarray, gpos: dict, dpu_gt: float, want: Path | None = None) -> dict:
    from common import domain_of
    with np.load(emb, allow_pickle=True) as z:
        Z = np.asarray(z["Z"], np.float64)
        subj = [str(s) for s in z["subjects"]]
        topo = np.asarray([str(t) for t in z["topologies"]])
        ckpt = Path(str(z["checkpoint"]))
    want = checkpoint(key) if want is None else want
    if ckpt.resolve() != want.resolve():
        raise SystemExit(f"{key}: embeddings of {ckpt}, expected {want}")
    import torch
    head = torch.load(ckpt, map_location="cpu", weights_only=False)["args"].get("head", "embed")
    u = Z[:, Z.shape[1] // 2:] if head == "dual" else Z[:, 1:]
    dpu = dp_of(ckpt)
    dom = np.asarray([domain_of(s) for s in subj])
    g = np.asarray([gpos[s] for s in subj])
    i, j = np.triu_indices(len(Z), 1)
    keep = (dom[i] == dom[j]) & (g[i] != g[j]) & (topo[i] != topo[j])
    i, j = i[keep], j[keep]
    m = np.linalg.norm(u[i] - u[j], axis=1) * dpu
    t = G[g[i], g[j]].astype(np.float64) * dpu_gt
    out = {"key": key, "head": head, "checkpoint": str(ckpt), "dp_per_unit": dpu, "n_meshes": len(Z),
           "n_pairs": int(len(i)), "median_dP_gt": float(np.median(t)), "median_dP_model": float(np.median(m)),
           "c_median": float(np.median(t) / np.median(m)), "c_ls": float((t * m).sum() / (m * m).sum())}
    for d in DOMS:
        k = dom[i] == d
        out[f"c_median_{d}"] = float(np.median(t[k]) / np.median(m[k])) if k.any() else float("nan")
    return out


def gt_sr() -> tuple[np.ndarray, dict, float]:
    with np.load(GT_SR, allow_pickle=True) as z:
        G = np.asarray(z["D_orig"], np.float32)
        gpos = {str(n): k for k, n in enumerate(z["names"])}
    return G, gpos, float(json.loads(GT_SR.with_suffix(".json").read_text())["dP_per_unit"])


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def calib_ckpt(ckpt: Path, arm: str, emb: Path, out: Path) -> None:
    """c of any checkpoint from the held-out embeddings (calib_ckpt.sbatch); json with the hashes."""
    import torch
    head = torch.load(ckpt, map_location="cpu", weights_only=False)["args"].get("head", "embed")
    if head != arm:
        raise SystemExit(f"{ckpt}: head {head}, expected {arm} (--arm)")
    G, gpos, dpu_gt = gt_sr()
    r = calib_one(str(ckpt), emb, G, gpos, dpu_gt, want=ckpt)
    with np.load(emb, allow_pickle=True) as z:
        subj = sorted({str(s) for s in z["subjects"]})
    from common import domain_of
    r.update(arm=arm, sha256_checkpoint=sha256(ckpt), embeddings=str(emb), sha256_embeddings=sha256(emb),
             gt=str(GT_SR), heldout_subjects={d: sum(domain_of(s) == d for s in subj) for d in DOMS},
             definition="fact_calib.calib_one: pairs of the same domain, different subjects and labels; c = median(d_P "
                        "GT-SR) / median(d_P model), c_ls = least squares without intercept")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1) + "\n")
    print(f"[calib] {ckpt}: c {r['c_median']:.4f} (LS {r['c_ls']:.4f}; bfm {r['c_median_bfm']:.3f} ict "
          f"{r['c_median_ict']:.3f} gnm {r['c_median_gnm']:.3f}), {r['n_pairs']} pairs -> {out}", flush=True)


def calib() -> None:
    G, gpos, dpu_gt = gt_sr()
    rows = []
    for key in CKPTS:
        emb = OUT_EMB / key / "embeddings.npz"
        if emb.exists():
            r = calib_one(key, emb, G, gpos, dpu_gt)
            rows.append(r)
            print(f"[calib] {key}: c {r['c_median']:.4f} (LS {r['c_ls']:.4f}; bfm {r['c_median_bfm']:.3f} ict "
                  f"{r['c_median_ict']:.3f} gnm {r['c_median_gnm']:.3f}), {r['n_pairs']} pairs", flush=True)
        else:
            print(f"[calib] {key}: held-out embeddings missing ({emb})", flush=True)
    if rows:
        with open(OUT_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[calib] {len(rows)} rows -> {OUT_CSV}", flush=True)


def load() -> dict:
    """{key: row} of factorized_calibration.csv (empty if missing); key as CKPTS."""
    if not OUT_CSV.exists():
        return {}
    return {r["key"]: {k: (v if k in ("key", "head", "checkpoint") else float(v)) for k, v in r.items()}
            for r in csv.DictReader(open(OUT_CSV))}


# ------------------------------------------------------------------------------- amendment 5: cs baselines

def heldout_pairs(names: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(i, j, domain) of the pairs of calib_one on the sorted names of the table: i < j, same domain, different subjects
    and labels."""
    with np.load(OPS_TABLE) as z:
        dmap = dict(zip([str(x) for x in z["names"]], [str(x) for x in z["domain"]]))
    sid = np.asarray([n[:-4].split("_GTready_", 1)[0] for n in names])
    lab = np.asarray([n[:-4].split("_GTready_", 1)[1] for n in names])
    dom = np.asarray([dmap[n] for n in names])
    i, j = np.triu_indices(len(names), 1)
    keep = (dom[i] == dom[j]) & (sid[i] != sid[j]) & (lab[i] != lab[j])
    return i[keep], j[keep], dom


_C: dict = {}          # name -> (cs coordinates, offset); inherited by the workers (fork)


def mesh_mm(path: Path, dom: str) -> tuple[np.ndarray, np.ndarray]:
    """(V in mm in the E12 frame of the domain, F) of a mesh staged by ``stage`` (as blmm.to_mm)."""
    import blmm
    V, F = blmm.load_raw(path)
    f = json.loads(FRAMES_E12.read_text())["domains"][dom]
    return f["u"] * V @ np.asarray(f["R"]).T + np.asarray(f["t"]), F


def _scalars(task):
    import blmm
    return blmm.mesh_scalars(*mesh_mm(Path(task[0]), task[1]))


def _bl_chunk(task):
    import blmm
    step, items = task
    return [blmm.pair_metrics(_C[a], _C[b], q, "cs", step)[BL_STEPS[step]] for a, b, q in items]


def baselines(in_dir: Path, table: Path, workers: int, steps: list) -> None:
    """ICP + Chamfer (fast step, all pairs) and per-pair NICP (nicp step, N_NICP pairs) in cs mode on the
    held-out staged by ``stage``; per-mesh scalars and L_d, CS_ref,d in OUT_BL."""
    import multiprocessing as mp
    import time
    import blmm
    with np.load(table) as z:
        names = [str(x) for x in z["names"]]
    with np.load(OPS_TABLE) as z:
        if sorted(str(x) for x in z["names"]) != sorted(names):
            raise SystemExit(f"{table}: meshes different from those of {OPS_TABLE}")
    order = np.argsort(names)
    names = [names[k] for k in order]
    i, j, dom = heldout_pairs(names)
    OUT_BL.mkdir(parents=True, exist_ok=True)
    sc_path = OUT_BL / "scalars.npz"
    if sc_path.exists():
        with np.load(sc_path) as z:
            if [str(x) for x in z["names"]] != names:
                raise SystemExit(f"{sc_path}: different names")
            sc = {k: z[k] for k in z.files if k not in ("names", "domain")}
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_scalars, [(str(in_dir / n), d) for n, d in zip(names, dom)], chunksize=2)
        sc = {k: np.asarray([r[k] for r in res]) for k in res[0]}
        blmm.atomic_savez(sc_path, names=np.asarray(names), domain=dom, **sc)
    orig = np.asarray([n.endswith("_GTready_original.npz") for n in names])
    prm = {d: {"L": float(np.median(sc["maxabs"][orig & (dom == d)])),
               "cs_ref": float(np.median(sc["cs"][orig & (dom == d)])), "n_ref": int((orig & (dom == d)).sum())}
           for d in DOMS}
    (OUT_BL / "params.json").write_text(json.dumps(
        {"definition": "blmm_scalars.py on the held-out originals of the domain: L = median of maxabs, cs_ref = median "
                       "of cs (mm, E12 frame)", "frames": str(FRAMES_E12), "domains": prm}, indent=1) + "\n")
    print(f"[calib-bl] {len(names)} meshes, {len(i)} pairs, parameters {prm}", flush=True)
    for k, (n, d) in enumerate(zip(names, dom)):
        Vmm, _ = mesh_mm(in_dir / n, d)
        # blmm.work_coords, cs mode
        _C[n] = ((Vmm - Vmm.mean(0)) / prm[d]["L"] * (prm[d]["cs_ref"] / sc["cs"][k]), np.zeros(3))
    with mp.get_context("fork").Pool(workers) as pool:
        for step in steps:
            q = np.arange(len(i)) if step == "fast" else \
                np.sort(np.random.default_rng(SEED).choice(len(i), N_NICP, replace=False))
            items = [(names[i[k]], names[j[k]], int(k)) for k in q]
            chunk = 16 if step == "fast" else 4
            t0 = time.time()
            res = pool.map(_bl_chunk, [(step, items[s:s + chunk]) for s in range(0, len(items), chunk)], chunksize=1)
            x = np.asarray([v for block in res for v in block], np.float64)
            unit = np.asarray([prm[d]["L"] / prm[d]["cs_ref"] for d in dom[i[q]]])
            blmm.atomic_savez(OUT_BL / f"{step}.npz", names=np.asarray(names), q=q, i=i[q], j=j[q], dP=x * unit,
                              metric=BL_STEPS[step], n_failed=int((~np.isfinite(x)).sum()))
            print(f"[calib-bl] {step}: {len(q)} pairs in {time.time() - t0:.0f}s, failed {int((~np.isfinite(x)).sum())}",
                  flush=True)


def k_of(t: np.ndarray, m: np.ndarray, dom: np.ndarray) -> dict:
    """k as c: ratio of the medians (primary), least squares without intercept, per domain."""
    ok = np.isfinite(m)
    t, m, dom = t[ok], m[ok], dom[ok]
    out = {"n_pairs": int(len(m)), "n_failed": int((~ok).sum()), "median_dP_gt": float(np.median(t)),
           "median_dP_bl": float(np.median(m)), "k_median": float(np.median(t) / np.median(m)),
           "k_ls": float((t * m).sum() / (m * m).sum())}
    for d in DOMS:
        out[f"k_median_{d}"] = float(np.median(t[dom == d]) / np.median(m[dom == d])) if (dom == d).any() else float("nan")
    return out


def calib_bl() -> None:
    with np.load(GT_SR, allow_pickle=True) as z:
        G = np.asarray(z["D_orig"], np.float32)
        gpos = {str(n): k for k, n in enumerate(z["names"])}
    dpu_gt = float(json.loads(GT_SR.with_suffix(".json").read_text())["dP_per_unit"])
    rows, fast = [], None
    for step, key in (("fast", "icp_cs"), ("nicp", "nicp_cs")):
        p = OUT_BL / f"{step}.npz"
        if not p.exists():
            print(f"[calib-bl] {key}: {p} missing", flush=True)
            continue
        with np.load(p) as z:
            names, q, i, j, m = [str(x) for x in z["names"]], z["q"], z["i"], z["j"], np.asarray(z["dP"], np.float64)
        g = np.asarray([gpos[n[:-4].split("_GTready_", 1)[0]] for n in names])
        dom = heldout_pairs(names)[2]
        t = G[g[i], g[j]].astype(np.float64) * dpu_gt
        rows.append({"key": key, "metric": BL_STEPS[step], **k_of(t, m, dom[i])})
        if step == "fast":
            fast = dict(zip(q.tolist(), m))
        elif fast is not None:
            rows.append({"key": "icp_cs_sub", "metric": BL_STEPS["fast"],
                         **k_of(t, np.asarray([fast[k] for k in q.tolist()]), dom[i])})
    for r in rows:
        print(f"[calib-bl] {r['key']}: k {r['k_median']:.4f} (LS {r['k_ls']:.4f}; bfm {r['k_median_bfm']:.3f} ict "
              f"{r['k_median_ict']:.3f} gnm {r['k_median_gnm']:.3f}), {r['n_pairs']} pairs, failed {r['n_failed']}",
              flush=True)
    if rows:
        with open(OUT_BL_CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[calib-bl] {len(rows)} rows -> {OUT_BL_CSV}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--in-dir", type=Path, required=True)
    s.add_argument("--table", type=Path, required=True)
    c = sub.add_parser("ckpt")
    c.add_argument("key", choices=list(CKPTS))
    sub.add_parser("calib")
    sub.add_parser("keys")
    b = sub.add_parser("bl")
    b.add_argument("--in-dir", type=Path, required=True)
    b.add_argument("--table", type=Path, required=True)
    b.add_argument("--workers", type=int, default=32)
    b.add_argument("--steps", default="fast,nicp")
    sub.add_parser("calib-bl")
    k = sub.add_parser("calib-ckpt")
    k.add_argument("--ckpt", type=Path, required=True)
    k.add_argument("--arm", default="factorized", choices=["factorized", "factorized2", "dual"])
    k.add_argument("--emb", type=Path, required=True, help="held-out embeddings of the checkpoint (calib_ckpt.sbatch)")
    k.add_argument("--out", type=Path, required=True, help="output json")
    a = ap.parse_args()
    if a.cmd == "stage":
        stage(a.in_dir, a.table)
    elif a.cmd == "calib-ckpt":
        calib_ckpt(a.ckpt, a.arm, a.emb, a.out)
    elif a.cmd == "bl":
        baselines(a.in_dir, a.table, a.workers, a.steps.split(","))
    elif a.cmd == "calib-bl":
        calib_bl()
    elif a.cmd == "ckpt":
        print(checkpoint(a.key))
    elif a.cmd == "keys":
        print(" ".join(CKPTS))
    else:
        calib()


if __name__ == "__main__":
    main()

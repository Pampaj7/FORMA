#!/usr/bin/env python3
"""Per-vertex maps from the FORMA codes (POST HOC, EXPLORATORY; ``design notes (not included)``): decoder data.

    experiments/run.sh experiments/pervertex/pv_data.py compact-stage                 (pv_compact.sbatch: raw meshes + scale table)
    FORMA_UGT_SPACE=open experiments/run.sh experiments/pervertex/pv_data.py open-make --workers 32     (pv_open.sbatch, CPU)
    FORMA_UGT_SPACE=open experiments/run.sh experiments/pervertex/pv_data.py open-embed                (pv_open.sbatch, GPU)
    v3_work/unified_gt/run.sh experiments/pervertex/pv_data.py open-truth                      (E8 space: FORMA_UGT_SPACE empty)

No step reads development or Ava-256 data.

``compact-stage`` (plan sec. 2, Compact s1): as ``fact_calib.stage`` (same sources as the C3M spec, RAW geometry,
table area_mm2 = u_d^2 area) but on the names of ``compact_items``: training (BFM all 392 ``train`` identities
of C3F, ICT and GNM 400 with ``rng(TSEED)``, 5 variants without crop), synthetic cases (crop of the 300 calibration
held-out identities, rexpr1 of the 100 held-out GNM) and ``N_OVERLAP`` held-out meshes already in the calibration embeddings
(pipeline check). Outputs in ``COMPACT_OPS``: ``in/`` (meshes), ``scale_table.npz``, ``names.npz`` (only the names,
for ``--dist_npz``), ``items.json``.

``open-make`` (Open): ``heldout.make`` with seed ``TSEED`` instead of HSEED, 400 identities per domain (ict, gnm,
flame2023), 6 views (one per discretization), ``--expr-frac 0``, space ``open``; output ``OPEN_TRAIN``.
``open-embed``: ``heldout.embed`` of FORMA-Open (``me_calib.checkpoint("open")``) on OPEN_TRAIN and MASSIVE_HELDOUT_OPEN ->
``RUNS/open_{train,heldout}_emb.npz`` (Z, key, domain, label, expression).
``open-truth`` (E8 space): for each group of the two sets, ``neutral_points(zid)`` + ``CanonTargets`` -> a (1478, 3, mm,
NOT weighted), S, c in ``RUNS/open_{train,heldout}_truth.npz``; check against the E8 targets of MASSIVE_HELDOUT (same
keys, maximum deviation).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "v3_work/trainer", REPO / "v3_work/trainer/tools", REPO / "experiments/data_scale", REPO / "experiments/massive",
           REPO / "experiments/massive_eval", REPO / "v3_work/stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

TSEED = 20261027                                        # seed of the plan (subset and new identities)
EV_T3 = REPO / "experiments/runs/evidence/trainer_v3"
C3F_SPLIT = EV_T3 / "ablations/c3f/split.json"
CALIB_EMB = EV_T3 / "factorized/calib_heldout/factorized_s1234/embeddings.npz"
COMPACT_OPS = REPO / "datasets/V3_OPS_CACHE/pervertex_compact"
OPEN_TRAIN = REPO / "datasets/PERVERTEX_OPEN_TRAIN"
OPEN_HELDOUT = REPO / "datasets/MASSIVE_HELDOUT_OPEN"
E8_HELDOUT = REPO / "datasets/MASSIVE_HELDOUT"
RUNS = REPO / "experiments/runs/pervertex"
LABELS5 = ("down8k", "noisy", "original", "remesh", "up60k")
N_TRAIN = {"bfm": None, "ict": 400, "gnm": 400}        # None = all
N_OVERLAP = 20
OPEN_DOMAINS = ("ict", "gnm", "flame2023")


# --------------------------------------------------------------------------------------------- Compact s1

def compact_items() -> dict:
    """{group: [file name]}: training, crop and rexpr1 of the held-out set, overlap check."""
    import fact_calib as fcal
    from common import domain_of
    split = json.loads(C3F_SPLIT.read_text())
    rng = np.random.default_rng(TSEED)
    train = {}
    for d, n in N_TRAIN.items():
        ids = sorted(s for s in split["train"] if domain_of(s) == d)
        train[d] = ids if n is None else sorted(str(s) for s in rng.choice(ids, n, replace=False))
    held = fcal.heldout_subjects()
    with np.load(CALIB_EMB, allow_pickle=True) as z:
        done = sorted(f"{s}_GTready_{t}.npz" for s, t in zip(z["subjects"], z["topologies"]))
    return {"train": [f"{s}_GTready_{t}.npz" for d in N_TRAIN for s in train[d] for t in LABELS5],
            "crop": [f"{s}_GTready_crop.npz" for d in held for s in held[d]],
            "rexpr1": [f"{s}_GTready_rexpr1.npz" for s in held["gnm"]],
            "overlap": sorted(str(x) for x in rng.choice(done, N_OVERLAP, replace=False))}


def compact_stage(a) -> None:
    """The lines of ``fact_calib.stage`` on the names of ``compact_items`` (raw meshes and scale table)."""
    import build_scale_table as bst
    import data_v3 as dv
    import fact_calib as fcal
    import global_v3
    from cache_budget import load_index, read_member
    from common import domain_of, split_name
    items = compact_items()
    names = sorted({n for v in items.values() for n in v})
    spec = json.loads(fcal.SPEC.read_text())
    sources = dv.collect_sources(spec)
    miss = [n for n in names if n not in sources]
    if miss:
        raise SystemExit(f"{len(miss)} meshes missing from the C3M spec sources (e.g. {miss[:3]})")
    tf = {**json.loads(bst.FRAMES.read_text())["domains"], **global_v3.EXTRA_FRAMES}
    idx = load_index(Path(spec["tar_index"]))
    pos = {str(n): i for i, n in enumerate(idx["names"])}
    handles: dict = {}
    in_dir = COMPACT_OPS / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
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
    table = COMPACT_OPS / "scale_table.npz"
    np.savez(table, names=np.asarray([r[0] for r in rows]), domain=np.asarray([r[1] for r in rows]),
             area_mm2=np.asarray([r[2] for r in rows]), area_raw=np.asarray([r[3] for r in rows]),
             maxabs_raw=np.asarray([r[4] for r in rows]), check=np.full(len(rows), np.nan))
    subj = sorted({split_name(n)[0] for n in names})
    np.savez(COMPACT_OPS / "names.npz", D_orig=np.zeros((len(subj), len(subj)), np.float32), names=np.asarray(subj))
    (COMPACT_OPS / "items.json").write_text(json.dumps(
        {"definition": "experiments/pervertex/pv_data.py compact-stage (design notes (not included))", "seed": TSEED,
         "n_train": N_TRAIN, "labels": LABELS5, "counts": {k: len(v) for k, v in items.items()},
         "by_domain": {d: sum(r[1] == d for r in rows) for d in N_TRAIN}, "items": items}, indent=1) + "\n")
    print(f"[pv] {len(rows)} meshes of {len(subj)} subjects in {in_dir} ({time.time() - t0:.0f}s); "
          f"{ {k: len(v) for k, v in items.items()} }", flush=True)


def compact_merge(a) -> None:
    """``compact_emb/part_*.npz`` (pv.sbatch compact_embed_part) -> ``embeddings.npz``: all the staged meshes, once."""
    out = RUNS / "compact_emb"
    parts = sorted(out.glob("part_*.npz"))
    Z, sub, top, fil, ck = [], [], [], [], set()
    for p in parts:
        with np.load(p, allow_pickle=True) as z:
            Z.append(np.asarray(z["Z"]))
            sub += [str(x) for x in z["subjects"]]
            top += [str(x) for x in z["topologies"]]
            fil += [str(x) for x in z["files"]]
            ck.add(str(z["checkpoint"]))
    names = sorted(f"{s}_GTready_{t}.npz" for s, t in zip(sub, top))
    have = sorted(p.name for p in (COMPACT_OPS / "ops").glob("*.npz") if not p.name.startswith("."))
    if names != have or len(ck) != 1:
        raise SystemExit(f"parts: {len(names)} meshes vs {len(have)} operators, checkpoint {ck}")
    np.savez(out / "embeddings.npz", Z=np.concatenate(Z), subjects=np.asarray(sub), topologies=np.asarray(top),
             files=np.asarray(fil), checkpoint=ck.pop(), parts=np.asarray([p.name for p in parts]))
    print(f"[pv] {len(parts)} parts, {len(names)} meshes -> {out / 'embeddings.npz'}", flush=True)


# ------------------------------------------------------------------------------------------------- Open

def open_make(a) -> None:
    """``heldout.make`` with TSEED: new identities of the same generators, all views neutral."""
    import heldout as H
    if os.environ.get("FORMA_UGT_SPACE", "") != "open":
        raise SystemExit("open-make: requires FORMA_UGT_SPACE=open (the training space of FORMA-Open)")
    H.HSEED = TSEED
    H.make(argparse.Namespace(out=str(OPEN_TRAIN), ids=a.ids, famos=0, views=6, expr_frac=0.0, k_eig=128,
                              workers=a.workers, force=a.force, domains=",".join(OPEN_DOMAINS)))
    p = OPEN_TRAIN / "heldout.json"
    d = json.loads(p.read_text())
    d["purpose"] = ("TRAINING of the per-vertex decoders (design notes (not included)): new identities, seed "
                    f"{TSEED} instead of HSEED, neutral views; this is NOT a held-out set")
    p.write_text(json.dumps(d, indent=1, default=str) + "\n")


def _rows_of(root: Path) -> dict:
    import heldout as H
    Hd = H.load_heldout(root, list(OPEN_DOMAINS))
    Hd["root"] = root
    return Hd


def open_embed(a) -> None:
    import me_calib
    import heldout as H
    import torch
    ck = me_calib.checkpoint("open")
    RUNS.mkdir(parents=True, exist_ok=True)
    for tag, root in (("heldout", OPEN_HELDOUT), ("train", OPEN_TRAIN)):
        out = RUNS / f"open_{tag}_emb.npz"
        if out.exists() and not a.force:
            print(f"[pv] {out}: already present", flush=True)
            continue
        Hd = _rows_of(root)
        t0 = time.time()
        Z, info = H.embed(ck, Hd, "cuda:0")
        r = Hd["rows"]
        np.savez(out, Z=Z, key=np.asarray([x["key"] for x in r]), domain=np.asarray([x["domain"] for x in r]),
                 label=np.asarray([x["label"] for x in r]), expr=np.asarray([str(x["expr"]) for x in r]),
                 checkpoint=str(ck), epoch=info["epoch"], gpu=torch.cuda.get_device_name())
        print(f"[pv] {tag}: Z {Z.shape} in {time.time() - t0:.0f}s ({torch.cuda.get_device_name()}) -> {out}", flush=True)


def _groups(root: Path) -> dict:
    """{key: (domain, zid, E8 fr if present)} from the shards."""
    from ring import Ring, ShardReader
    out = {}
    for _, p in sorted(Ring(root / "ring").seqs().items()):
        rd = ShardReader(p)
        for g, hg in enumerate(rd.groups):
            if hg["domain"] in OPEN_DOMAINS:
                out[hg["key"]] = (hg["domain"], rd.zid(g), np.asarray(rd.target(g, "fr"), np.float64))
    return out


def open_truth(a) -> None:
    import sources as S
    from targets import CanonTargets
    if os.environ.get("FORMA_UGT_SPACE", ""):
        raise SystemExit("open-truth: the truth is in the E8 space (FORMA_UGT_SPACE empty)")
    srcs = S.build_sources(list(OPEN_DOMAINS), S.Unified(), release=True)
    tg = CanonTargets(srcs)
    sq = tg.sq[:, 0]
    e8 = _groups(E8_HELDOUT)
    rep = {}
    for tag, root in (("heldout", OPEN_HELDOUT), ("train", OPEN_TRAIN)):
        G = _groups(root)
        keys = sorted(G)
        A, S_, c, dom = [], [], [], []
        dev = []
        for k in keys:
            d, zid, _ = G[k]
            t = tg(d, srcs[d].neutral_points(zid))
            a = np.asarray(t["fr"], np.float64).reshape(-1, 3) / sq[:, None]
            A.append(a.astype(np.float32))
            S_.append(float(t["S"]))
            c.append(np.asarray(t["c"], np.float64))
            dom.append(d)
            if tag == "heldout":                    # the training keys repeat the heldout/<d>/<i> scheme
                dev.append(float(np.abs(np.asarray(t["fr"], np.float64) - e8[k][2]).max()))
        np.savez(RUNS / f"open_{tag}_truth.npz", a=np.stack(A), S=np.asarray(S_), c=np.stack(c), key=np.asarray(keys),
                 domain=np.asarray(dom))
        rep[tag] = {"groups": len(keys), "vs_massive_heldout_E8": {"n": len(dev), "max_abs": max(dev) if dev else None}}
        print(f"[pv] E8 truth {tag}: {len(keys)} groups; vs MASSIVE_HELDOUT {rep[tag]['vs_massive_heldout_E8']}",
              flush=True)
    (RUNS / "open_truth.json").write_text(json.dumps(rep, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("compact-stage", "compact-merge", "open-make", "open-embed", "open-truth"))
    p.add_argument("--ids", type=int, default=400)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    {"compact-stage": compact_stage, "compact-merge": compact_merge, "open-make": open_make, "open-embed": open_embed, "open-truth": open_truth}[a.step](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Data of the v2 distillation: sources, subjects, input meshes of the student and targets of the teacher.

The only place where it is decided WHICH meshes enter (read by ``teacher_labels.py`` and
``train_distill_v2.py``, so the labels of the teacher cover exactly the inputs of the
student). Protocol in ``experiments/runs/distill_v2/protocol.md``.

Sources (input frame of the student: ICT canonical, +Y up and nose +Z):
  ``bfm``       the 392 BFM training subjects of the joint model + the 16 of the online eval (validation), the 5
                topologies without crop; geometry ``REMESH/npz_data_topo_500``, operators recomputed
                in the job with Rx(180) and flipped faces (``prepass_ops.apply_frame``, like ``zs_stage``);
  ``ict5k``     ICT-5000 of the pilot (training of the joint model + 84 held-out for validation), 5 topologies and
                ``rexpr``; operators of the views in use (already in the ICT frame);
  ``ictscale``  the first ``N_ICTSCALE`` new ICT (``datasets/ICT_SCALE``, shards 0-39, all in the training
                of ``split_scale.json`` and checked against ``heldout_frozen``), operators in the job;
  ``gnm``       GNM Head (``datasets/GNM_DISTILL``, ``gen_gnm_shard.py``): 10,000 for training and 100 for
                validation, operators in the job.
For ``ictscale`` and ``gnm`` (training) every identity enters with ``K_NEUTRAL`` random neutral topologies among
the 5 without crop and ONE random expression among its own (``SeedSequence([SEED_SELECT, number])``): the RAM
does not hold all the topologies of 20,000 identities, and the variety moves to the identities. The
GNM validation subjects enter with all topologies and all expressions.

Target of the teacher: (subject, ``original``) for a neutral topology, (subject, ``rexpr<k>``)
for an expression. Domain of the teacher (camera and crop): ``bfm``, ``ict`` (= ``ict5k``),
``ictscale``, ``gnm``.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
DS = REPO_ROOT / "datasets"
SPLIT_JSON = EXPERIMENTS_DIR / "data_scale" / "split_scale.json"
FROZEN_JSON = EXPERIMENTS_DIR / "data_scale" / "heldout_frozen.json"
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")
ICTSCALE_SHARDS = DS / "ICT_SCALE" / "shards"
GNM_SHARDS = DS / "GNM_DISTILL" / "shards"
N_ICTSCALE = 10000
ICTSCALE_FIRST = 20000
GNM_BASE, GNM_TOTAL, GNM_VAL = 100000, 10100, 100
K_NEUTRAL = 1
SEED_SELECT = 20261013
BFM_CANON = {"bfm": {"R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "flip_faces": True}}
PILOT_TEACHER = EXPERIMENTS_DIR / "runs" / "distill_pilot" / "teacher"


def num(sid: str) -> int:
    return int(sid[2:])


def source_of(sid: str) -> str:
    n = num(sid)
    if n < 1000:
        return "bfm"
    if 10000 <= n < 15000:
        return "ict5k"
    if 20000 <= n < 70000:
        return "ictscale"
    if GNM_BASE <= n < GNM_BASE + GNM_TOTAL:
        return "gnm"
    raise ValueError(f"{sid}: no source")


def subjects(source: str) -> tuple[list[str], list[str]]:
    """(training, validation) of a source."""
    if source in ("bfm", "ict5k"):
        dom = "bfm" if source == "bfm" else "ict"
        z = np.load(PILOT_TEACHER / dom / "teacher.npz")
        sp = dict(zip([str(s) for s in z["subjects"]], [str(x) for x in z["split"]]))
        return sorted(s for s, x in sp.items() if x == "train"), sorted(s for s, x in sp.items() if x == "val")
    if source == "ictscale":
        split = json.loads(SPLIT_JSON.read_text())
        frozen = json.loads(FROZEN_JSON.read_text())
        train = [f"id{ICTSCALE_FIRST + j}" for j in range(N_ICTSCALE)]
        bad = set(train) & (set(frozen["bfm"]) | set(frozen["ict_view"]) | set(split["heldout"]))
        if bad or not set(train) <= set(split["train"]):
            raise SystemExit(f"ictscale: subjects outside the training of the split: {sorted(bad)[:5]}")
        return train, []
    if source == "gnm":
        ids = [f"id{GNM_BASE + j}" for j in range(GNM_TOTAL)]
        return ids[: GNM_TOTAL - GNM_VAL], ids[GNM_TOTAL - GNM_VAL:]
    raise ValueError(source)


def _rexpr_by_subject(members) -> dict[str, list[str]]:
    """Subject -> ``rexpr<k>`` labels present among the members of the shards (a single pass)."""
    out: dict[str, list[str]] = {}
    for m in members:
        sid, _, rest = m.partition("_GTready_")
        if rest.startswith("rexpr"):
            out.setdefault(sid, []).append(rest[:-4])
    return {s: sorted(v) for s, v in out.items()}


def tar_members(source: str) -> dict[str, list[tuple[str, int]]]:
    """Name of the member -> list of (tar, index); for ``ictscale`` from the index of the tar files."""
    out: dict[str, list] = {}
    if source == "ictscale":
        with np.load(ICTSCALE_SHARDS / "index.npz") as z:
            for i, n in enumerate(z["names"]):
                out.setdefault(str(n), []).append(("index", i))
        return out
    for t in sorted(GNM_SHARDS.glob("gnm_shard_*.tar")):
        with tarfile.open(t) as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".npz"):
                    out.setdefault(m.name, []).append((str(t), 0))
    return out


def select(source: str, sid: str, available_rexpr: list[str], val: bool) -> list[tuple[str, str]]:
    """(input label, key of the teacher) for a subject."""
    if source == "bfm":
        return [(t, "original") for t in NOCROP]
    if val or source == "ict5k":
        return [(t, "original") for t in NOCROP] + [(r, r) for r in available_rexpr]
    rng = np.random.default_rng(np.random.SeedSequence([SEED_SELECT, num(sid)]))
    topo = rng.choice(len(NOCROP), size=K_NEUTRAL, replace=False)
    out = [(NOCROP[int(i)], "original") for i in sorted(topo)]
    if available_rexpr:
        r = available_rexpr[int(rng.integers(len(available_rexpr)))]
        out.append((r, r))
    return out


def plan(sources) -> list[dict]:
    """One row per input mesh: sid, label, key (target), split, source, origin.

    ``origin``: ("ops", path) operators already computed; ("geom", path) geometry on disk;
    ("tar", member) geometry in a shard.
    """
    rows = []
    for src in sources:
        train, val = subjects(src)
        members = tar_members(src) if src in ("ictscale", "gnm") else {}
        names = set(members)
        rexpr_of = _rexpr_by_subject(names)
        ict5k_rexpr = {}
        if src == "ict5k":
            z = np.load(PILOT_TEACHER / "ict" / "teacher.npz")
            for s, t in zip(z["subjects"], z["topologies"]):
                if str(t).startswith("rexpr"):
                    ict5k_rexpr.setdefault(str(s), []).append(str(t))
        for split, ids in (("train", train), ("val", val)):
            for sid in ids:
                if src in ("ictscale", "gnm"):
                    avail = rexpr_of.get(sid, [])
                else:
                    avail = sorted(ict5k_rexpr.get(sid, []))
                for label, key in select(src, sid, avail, split == "val"):
                    name = f"{sid}_GTready_{label}.npz"
                    if src == "bfm":
                        origin = ("geom", str(DS / "REMESH" / "npz_data_topo_500" / name))
                    elif src == "ict5k":
                        origin = ("ops", str(DS / "ICT" / "expressions_random_withops" / f"{sid}_rexpr_{label[5:]}.npz")
                                  if label.startswith("rexpr") else str(DS / "ICT" / "train_ready" / "npz_withops" / name))
                    else:
                        if name not in names:
                            raise SystemExit(f"{src}: member missing {name}")
                        origin = ("tar", name)
                    rows.append({"sid": sid, "label": label, "key": key, "split": split, "source": src,
                                 "origin": origin})
    return rows


def teacher_meshes(source: str) -> list[tuple[str, str, str]]:
    """(sid, label to annotate, split) for ``ictscale`` / ``gnm``: the keys of the targets."""
    seen = {}
    for r in plan([source]):
        seen[(r["sid"], r["key"])] = r["split"]
    return sorted((s, k, sp) for (s, k), sp in seen.items())


def extract(source: str, wanted: list[str], dest: Path) -> dict[str, Path]:
    """Members ``wanted`` of the shards of ``source`` written to ``dest`` (those already present skipped)."""
    dest.mkdir(parents=True, exist_ok=True)
    want = set(wanted)
    out = {}
    if source == "ictscale":
        import sys
        sys.path.insert(0, str(EXPERIMENTS_DIR / "data_scale"))
        from cache_budget import load_index, read_member
        idx = load_index(ICTSCALE_SHARDS / "index.npz")
        handles: dict = {}
        try:
            for i, n in enumerate(idx["names"]):
                n = str(n)
                if n in want:
                    p = dest / n
                    if not p.exists():
                        p.write_bytes(read_member(idx, i, handles))
                    out[n] = p
        finally:
            for fh in handles.values():
                fh.close()
    else:
        for t in sorted(GNM_SHARDS.glob("gnm_shard_*.tar")):
            with tarfile.open(t) as tar:
                for m in tar:
                    if m.name in want:
                        p = dest / m.name
                        if not p.exists():
                            with tar.extractfile(m) as fh:
                                p.write_bytes(fh.read())
                        out[m.name] = p
    missing = want - set(out)
    if missing:
        raise SystemExit(f"{source}: {len(missing)} members not found, e.g. {sorted(missing)[:3]}")
    return out


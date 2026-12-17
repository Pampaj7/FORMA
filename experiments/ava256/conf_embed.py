#!/usr/bin/env python3
"""Ava-256, confirmatory test: [s, u] embedding of the models on the views of a domain from spec (PROTOCOL_CONFIRMATORY,
sect. 7.1 and 10), with the pipeline of the dev views of the matrix. Acceptance-tested on HIFI3D with the SAME code (spec
``experiments/ava256/spec/hifi3d_full.json``: the 600 meshes of ``form_hifi`` and the NOT evaluated pool of D3, ``conf_shakedown.py
embed``). No step reads GT.

    experiments/run.sh experiments/ava256/conf_embed.py stage --spec <json>                       (conf.sbatch, step embed-stage)
    EXPERIMENTS_NV=--nv experiments/run.sh experiments/ava256/conf_embed.py run --spec <json>             (conf.sbatch, step embed; A100)

Sets (``embed.sets`` of the spec): {name: {dir, subjects ("subjects" = the evaluated subjects of the spec, "head" = the R6
block, ``head.subjects``), labels, scale_table, arms, role}}. Ava-256: ``eval_view`` (200 x 6 topologies: the two seeds and C3M
e123, sect. 9) and ``calib_view`` (56 x 5 without crop, ``diag.LABELS``: the two seeds, R6 block). Arms = keys of
``columns.models`` (the seeds) or ``columns.desc_models`` (C3M): checkpoint and sha256.

``stage``: per set, one link per mesh in ``<embed.ops_root>/<set>/in`` (the file of the view, unchanged: like
``zs_stage.py`` and ``d3_pools.py``) and ``names.npz`` with the subject ids in ``names`` and ``D_orig`` of zeros.
``zs_embed.py`` reads from ``--dist_npz`` ONLY the names (``load_gt_distance_matrix``: the subjects to keep); here no GT
enters the embedding (``d3_embed.sbatch`` passed it the gt_matrix of the view, which on Ava-256 is not read). The
operators (``v2_work/potential/areanorm_operators.py --k-eig 128``, like ``d3.sbatch``) are computed by ``conf.sbatch`` in
``<embed.ops_root>/<set>/ops``, in shards, with the count check.

``run``: per set and arm a new process (``one``: the hooks of ``eval_v3.install`` are installed once
per process), which checks the sha256 of the checkpoint and that the operators are exactly the staged meshes, then
runs ``eval_v3.main`` on ``experiments/zs3dmm/zs_embed.py`` with the arguments of ``d3_embed.sbatch`` (``ARGS``),
``FORMA_V3_FACTORIZED_OUT=full``, ``FORMA_EVAL_SCENARIOS=clean``, ``FORMA_V3_SCALE_TABLES`` = the table of the set.
Domain rotation: ``global_v3.rotations`` reads R_d from ``e12/frames.json`` by NAME of the domain of the table; an
absent domain (Ava-256: ``ava256``, ``ava_scale_table.py``) enters ``global_v3.EXTRA_FRAMES`` with u and R of the frame
of the spec (= ``frame.json``, sect. 11.8); a present domain must have exactly the R of the spec (HIFI3D: equal).
GPU mandatory (``zs_embed`` would silently fall back to the CPU), of class ``embed.gpu`` of the spec (v5: ``A100``,
that of the development embeddings; the TF32 of the container stays active as in development). Output ``<work>/embed/<set>/<arm>/``
``embeddings.npz`` (zs_embed format: ``Z`` = [s, u], ``subjects``, ``topologies``, ``files``, ``checkpoint``) and
``<evidence>/embed/<set>/<arm>.json`` (meshes, checkpoint and sha256, table and sha256, domain, origin of R, GPU,
node, job). Non-acceptance-test spec: the outputs must be the paths read by ``conf_eval.py``, ``conf_head.py`` and
``conf_desc.py`` (``columns.models``, ``columns.desc_models``, ``head.embeddings``); in the acceptance tests those paths are the
development references (comparison in ``conf_shakedown.py embed``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
import conf_common as cc  # noqa: E402

TRAINER = cc.REPO / "v3_work" / "trainer"
ZS_EMBED = cc.EXPERIMENTS / "zs3dmm" / "zs_embed.py"
# arguments of d3_embed.sbatch (embed_one), after --model_path / --data_dir / --dist_npz
ARGS = ("--checkpoint_selector", "best_by_clean", "--subject_split", "all", "--eval_fraction", "0.2", "--max_subjects", "0",
        "--max_meshes_per_subject_eval", "10", "--preload_workers", "8", "--pair_mode", "cross_topology", "--seed", "1234")
ENV = {"FORMA_V3_FACTORIZED_OUT": "full", "FORMA_EVAL_SCENARIOS": "clean"}


def arms_of(s: dict) -> dict:
    """{arm: entry of ``columns.models`` or ``columns.desc_models``} (checkpoint, checkpoint_sha256, c, embeddings)."""
    return {**s["columns"]["models"], **(s["columns"].get("desc_models") or {})}


def subjects_of(s: dict, st: dict) -> list[str]:
    return sorted(s["subjects"] if st["subjects"] == "subjects" else s["head"]["subjects"])


def items_of(s: dict, name: str) -> list[tuple[str, str, Path]]:
    """(subject, label, path) of the meshes of the set."""
    st = s["embed"]["sets"][name]
    d = cc.rp(st["dir"])
    return [(x, t, d / f"{x}_GTready_{t}.npz") for x in subjects_of(s, st) for t in st["labels"]]


def ops_root(s: dict, name: str) -> Path:
    return cc.rp(s["embed"]["ops_root"]) / name


def out_path(s: dict, name: str, arm: str) -> Path:
    return cc.work(s) / "embed" / name / arm / "embeddings.npz"


def check_spec(s: dict) -> None:
    """Sets and arms of the spec; non-acceptance-test spec: outputs = paths read by the chain."""
    import diag
    E, arms = s["embed"], arms_of(s)
    for name, st in E["sets"].items():
        if st["role"] == "head" and (st["subjects"] != "head" or list(st["labels"]) != list(diag.LABELS)):
            raise SystemExit(f"{name}: the R6 block wants the head subjects and the labels {diag.LABELS}")
        if st["role"] == "eval" and (st["subjects"] != "subjects" or sorted(st["labels"]) != sorted(s["topologies"])):
            raise SystemExit(f"{name}: the evaluated set wants the subjects and the topologies of the spec")
        miss = [a for a in st["arms"] if a not in arms]
        if miss:
            raise SystemExit(f"{name}: arms {miss} without checkpoint in the spec")
        if s.get("shakedown"):
            continue
        for a in st["arms"]:
            want = arms[a]["embeddings"] if st["role"] == "eval" else s["head"]["embeddings"][a]
            if cc.rp(want).resolve() != out_path(s, name, a).resolve():
                raise SystemExit(f"{name} {a}: output {out_path(s, name, a)} different from the read path ({want})")


# ------------------------------------------------------------------------------------------ staging

def step_stage(spec: Path) -> None:
    s = cc.load(spec)
    if s.get("freeze"):
        cc.verify(s)
    check_spec(s)
    rep = {}
    for name, st in s["embed"]["sets"].items():
        items = items_of(s, name)
        miss = [str(p) for _, _, p in items if not p.exists()]
        if miss:
            raise SystemExit(f"{name}: {len(miss)} meshes missing (e.g. {miss[:2]})")
        root = ops_root(s, name)
        d = root / "in"
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob("*.npz"):
            stale.unlink()
        for _, _, p in items:
            (d / p.name).symlink_to(p.resolve())
        subj = subjects_of(s, st)
        np.savez(root / "names.npz", D_orig=np.zeros((len(subj), len(subj)), np.float32), names=np.asarray(subj))
        rep[name] = {"meshes": len(items), "subjects": len(subj), "labels": list(st["labels"]), "in": str(d),
                     "ops": str(root / "ops")}
        print(f"[conf-embed] {name}: {len(items)} meshes staged in {d}", flush=True)
    cc.atomic_json(cc.evidence(s) / "embed" / "stage.json", {"spec": s["_path"], "sets": rep, **cc.stamp()})


# ------------------------------------------------------------------------------------------ embedding

def step_run(spec: Path, only_set: str | None, only_arm: str | None) -> None:
    s = cc.load(spec)
    if s.get("freeze"):
        cc.verify(s)
    check_spec(s)
    for name, st in s["embed"]["sets"].items():
        if only_set and name != only_set:
            continue
        for arm in st["arms"]:
            if only_arm and arm != only_arm:
                continue
            if out_path(s, name, arm).exists():
                print(f"[conf-embed] {out_path(s, name, arm)}: already present, skipping", flush=True)
                continue
            r = subprocess.run([sys.executable, str(THIS / "conf_run.py"), __file__, "one", "--spec", str(spec), "--set",
                                name, "--arm", arm])                 # v7: the child also records the modules
            if r.returncode:
                raise SystemExit(f"{name} {arm}: embedding failed ({r.returncode})")


def domain_rotation(s: dict, table: Path) -> tuple[str, str]:
    """(domain of the table, origin of R_d): adds the domain to ``global_v3.EXTRA_FRAMES`` if missing."""
    import global_v3
    with np.load(table) as z:
        doms = sorted({str(d) for d in z["domain"]})
    if len(doms) != 1:
        raise SystemExit(f"{table}: domains {doms}, expected a single one")
    dom, f = doms[0], s["frame"]
    known = global_v3.rotations()
    if dom in known:
        if not np.array_equal(known[dom], np.asarray(f["R"], dtype=np.float64)):
            raise SystemExit(f"{dom}: R of frames.json different from that of the spec")
        return dom, "e12/frames.json (equal to the spec)"
    global_v3.EXTRA_FRAMES[dom] = {"u": float(f["u"]), "R": f["R"], "unit_source": f"spec {s['_path']}"}
    return dom, f"spec {s['_path']} (frame.json)"


def step_one(spec: Path, name: str, arm: str) -> None:
    import torch
    s = cc.load(spec)
    st, a = s["embed"]["sets"][name], arms_of(s)[arm]
    if not torch.cuda.is_available():
        raise SystemExit("embedding without GPU: zs_embed would fall back to the CPU")
    if s["embed"]["gpu"] not in torch.cuda.get_device_name():               # v5: GPU class of development
        raise SystemExit(f"GPU {torch.cuda.get_device_name()}, required {s['embed']['gpu']} (embed.gpu of the spec)")
    ck = cc.rp(a["checkpoint"])
    got = cc.sha256(ck)
    if got != a["checkpoint_sha256"]:
        raise SystemExit(f"{arm}: sha256 of the checkpoint {got}, expected {a['checkpoint_sha256']}")
    root = ops_root(s, name)
    want = sorted(p.name for _, _, p in items_of(s, name))
    have = sorted(p.name for p in (root / "ops").glob("*.npz") if not p.name.startswith("."))
    if have != want:
        raise SystemExit(f"{name}: operators {len(have)} against {len(want)} staged meshes")
    table = cc.rp(st["scale_table"])
    sys.path.insert(0, str(TRAINER))
    dom, rsrc = domain_rotation(s, table)
    out = out_path(s, name, arm)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(ENV, FORMA_V3_SCALE_TABLES=str(table))
    import eval_v3
    t0 = time.time()
    sys.argv = [eval_v3.__file__, "--", str(ZS_EMBED), "--model_path", str(ck), "--data_dir", str(root / "ops"),
                "--dist_npz", str(root / "names.npz"), *ARGS, "--embeddings_out", str(out)]
    with torch.no_grad():
        eval_v3.main()
    with np.load(out, allow_pickle=True) as z:
        keys = sorted(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
        Z = np.asarray(z["Z"])
    if keys != sorted((x, t) for x, t, _ in items_of(s, name)) or not np.isfinite(Z).all():
        raise SystemExit(f"{out}: meshes different from the staged ones or non-finite embeddings")
    rep = {"set": name, "arm": arm, "meshes": len(keys), "Z_shape": list(Z.shape), "checkpoint": a["checkpoint"],
           "checkpoint_sha256": got, "scale_table": st["scale_table"], "scale_table_sha256": cc.sha256(table),
           "domain": dom, "rotation_source": rsrc, "ops": str(root / "ops"), "args": list(ARGS), "env": ENV,
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seconds": time.time() - t0,
           "npz": str(out), "modules_sha256": cc.loaded_modules(), **cc.stamp()}
    cc.atomic_json(cc.evidence(s) / "embed" / name / f"{arm}.json", rep)
    print(f"[conf-embed] {name} {arm}: Z {tuple(Z.shape)} on {rep['gpu']} in {rep['seconds']:.0f}s -> {out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("stage", "run", "one"))
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--set", default=None)
    p.add_argument("--arm", default=None)
    a = p.parse_args()
    sys.path.insert(0, str(cc.EXPERIMENTS / "diagnostics"))
    if a.step == "stage":
        step_stage(a.spec)
    elif a.step == "run":
        step_run(a.spec, a.set, a.arm)
    else:
        step_one(a.spec, a.set, a.arm)


if __name__ == "__main__":
    main()

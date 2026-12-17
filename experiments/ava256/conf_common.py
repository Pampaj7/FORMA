#!/usr/bin/env python3
"""Ava-256, confirmatory test: shared part of the chain from spec (``conf_protocols.py``, ``conf_head.py``,
``conf_eval.py``) and checks of sect. 11 of the protocol.

    v3_work/unified_gt/run.sh experiments/ava256/conf_common.py verify --spec experiments/ava256/spec/ava256.json
    experiments/recon/run_recon.sh mica experiments/ava256/conf_common.py versions --spec experiments/ava256/spec/ava256.json
    v3_work/unified_gt/run.sh experiments/ava256/conf_common.py sha        (sha256 of the scripts of the chain, for sect. 11)
    v3_work/unified_gt/run.sh experiments/ava256/conf_common.py host --spec <json> --role bp     (v7: mandated node)
    v3_work/unified_gt/run.sh experiments/ava256/conf_common.py modules --spec <json>  (v7: modules imported by an acceptance test)

Spec = one json per domain (``experiments/ava256/spec/``): the same format for Ava-256 and for the acceptance tests on the development
domains, which go through the SAME code. Keys (besides those of ``pr_common.view`` and ``blmm.register_spec``):
``shakedown`` (true only on the development domains), ``freeze`` (true: checks of sect. 11 before reading the data),
``gt`` {fr, sr}, ``boot_seed``, ``pairs`` (subsample, acceptance test only), ``columns`` (sources of the columns of the
evaluator), ``head`` (R6 block), ``detector`` (expected weights and versions), ``out`` {work, evidence}; v4: ``embed``
(sets and operators of the embedding, ``conf_embed.py``) and ``desc`` (descriptors, ``conf_desc.py``).

v7, code frozen at runtime: with ``CONF_FROZEN_COMMIT`` in the environment (mandatory with ``freeze``) ``verify``
checks that the HEAD of the repo it runs from is that commit and that no tracked file is modified (``git status
--porcelain --untracked-files=no``): on Ava-256 it runs from a worktree at the frozen commit (``conf_worktree.sh``).
``loaded_modules``: sha256 of the repo modules imported by the process and by its children (log of ``conf_run.py``,
``CONF_IMPORT_LOG``; without log, ``sys.modules``), written in ``verify.json`` and in the outputs. ``require_host``: mandated
node of a step (``host --role <role>`` for the steps that do not go through here: fit B).

``verify`` (sect. 11; a single mismatch -> RuntimeError): sha256 of the bytes of the manifests in git, ``ava_freeze.verify_frozen()``,
``verify_frozen_supp()``, ``ava_calib.verify_calib()``, sha256 of the checkpoints (seeds and, v4, ``columns.desc_models``:
C3M e123), of the detector weights, of
``template.npz`` and ``corr/ava256.npz``, frame and subjects of the spec against ``frame.json`` and ``split.json``. ``versions``
(in the MICA venv): versions of insightface and onnxruntime against the spec. Without ``freeze`` (acceptance tests) only the checks
that do not touch Ava-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
# scripts of the chain (sect. 11 of the protocol): sha256 of the bytes, in order
SCRIPTS = ("experiments/ava256/conf_common.py", "experiments/ava256/conf_protocols.py", "experiments/ava256/conf_head.py",
           "experiments/ava256/conf_eval.py", "experiments/ava256/conf_shakedown.py", "experiments/ava256/conf.sbatch",
           "experiments/ava256/spec/ava256.json", "experiments/ava256/ava_freeze.py", "experiments/ava256/ava_calib.py",
           "experiments/competitors/protocols/pr_common.py", "experiments/competitors/protocols/pr_landmarks.py",
           "experiments/competitors/protocols/pr_metrics.py", "experiments/competitors/protocols/pr_run.py",
           "experiments/competitors/protocols/pr_noise.py", "experiments/competitors/protocols/pr_noise_detect.py",
           "experiments/baselines_mm/blmm.py", "experiments/baselines_mm/blmm_scalars.py", "experiments/baselines_mm/blmm_pairs.py",
           "experiments/baselines_mm/blmm_template.py", "experiments/baselines_param/bp.py", "experiments/baselines_param/bp_fit.py",
           "experiments/baselines_param/bp_fit_e1.py", "experiments/baselines_param/bp_e2.py", "experiments/full_matrix/fm_eval.py",
           "experiments/diagnostics/d3_head.py", "experiments/diagnostics/d3_e2.py", "experiments/diagnostics/d3_stats.py",
           "experiments/diagnostics/diag.py", "v3_work/trainer/tools/fact_paired.py",
           # v4: embedding and descriptors outside conf_eval (conf_embed.py, conf_desc.py) and what they import
           "experiments/ava256/conf_embed.py", "experiments/ava256/conf_desc.py", "experiments/zs3dmm/zs_embed.py", "v3_work/trainer/eval_v3.py",
           "v3_work/trainer/global_v3.py", "v2_work/potential/areanorm_operators.py", "experiments/full_matrix/fm_compute.py",
           "experiments/competitors/comp_spectral.py", "experiments/baselines_param/bp_paired.py", "experiments/baselines_param/bp_paired_e2.py",
           "experiments/baselines_mm/blmm_eval.py", "experiments/diagnostics/g0_teacher.py", "experiments/competitors/gw_percettivi/gp_common.py",
           "experiments/competitors/gw_percettivi/gp_gw.py", "experiments/competitors/gw_percettivi/gp_percettivi.py",
           "experiments/ava256/spec/hifi3d_full.json", "experiments/ava256/spec/hifi3d_det.json",
           # v6: ULRSSM (descriptive); third-party code outside the repo at commit ulr_common.ULRSSM_COMMIT
           "experiments/competitors/ulrssm/ulr_common.py", "experiments/competitors/ulrssm/ulr_eval.py",
           # v7: launch, worktree and tracking spec (the other modules: conf_common.py modules on that acceptance test)
           "experiments/ava256/conf_run.py", "experiments/ava256/conf_worktree.sh", "experiments/ava256/spec/hifi3d_trace.json")
# v8: external clones imported by the chain through a repo path (link in the worktree): expected commit, clean
# tree (``verify``), sha256 of the imported files recorded as ``<clone>/<path>`` (``loaded_modules``)
EXTERNAL_CLONES = {"diffusion-net": "b1019b049597711d10259ce28250f7dfc4335a2b"}
MANIFESTS = {"experiments/ava256/freeze_manifest.json": "e485fb7c44f0638ef3111343ba8741a3febae80be35f8fcdae14ae0839d5f365",
             "experiments/ava256/freeze_manifest_supp.json": "c6d2157a145fa29e7a8415dc60aa1bd98e9edfdf2bc38563356cc15f16f3b02e",
             "experiments/ava256/calib_manifest.json": "d3657a186525dd32c7e152356047204a2bbfad86fd65a098d9895db91b1a3af7",
             "experiments/ava256/split.json": "08234346a85c84188bcba3ed54debd38b79836e77fd968e591175e5b5457b7ec"}


def rp(p) -> Path:
    """Path of the spec: absolute or relative to the repo root."""
    return Path(p) if Path(p).is_absolute() else REPO / p


def load(spec: Path) -> dict:
    s = json.loads(Path(spec).read_text())
    s["_path"] = str(spec)
    return s


def work(s: dict) -> Path:
    return rp(s["out"]["work"])


def evidence(s: dict) -> Path:
    return rp(s["out"]["evidence"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default) + "\n")
    os.replace(tmp, path)


def _default(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------------------------------ checks (sect. 11)

# ------------------------------------------------------------------------------------------ v7: code and nodes

def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def frozen_code(s: dict) -> dict:
    """HEAD = ``CONF_FROZEN_COMMIT`` and no tracked file modified; mandatory with ``freeze``."""
    want = os.environ.get("CONF_FROZEN_COMMIT", "")
    if not want:
        if s.get("freeze"):
            raise RuntimeError("CONF_FROZEN_COMMIT missing: on Ava-256 one runs from the worktree of the frozen commit")
        return {"checked": False}
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    rep = {"checked": True, "repo": str(REPO), "head": head, "frozen_commit": want, "dirty": dirty.splitlines()[:50]}
    if not head.startswith(want) or len(want) < 7:
        raise RuntimeError(f"HEAD {head} different from the frozen commit {want}")
    if dirty:
        raise RuntimeError(f"tracked files modified in the repo being run from: {dirty.splitlines()[:5]}")
    return rep


def external_clones() -> dict:
    """Commit and clean tree of every clone of ``EXTERNAL_CLONES``; a mismatch -> RuntimeError."""
    out = {}
    for name, want in EXTERNAL_CLONES.items():
        root = (REPO / name).resolve()
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        d = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True)
        head, dirty = r.stdout.strip(), d.stdout.strip()
        out[name] = {"path": str(root), "head": head, "dirty": dirty.splitlines()[:20]}
        if r.returncode or head != want:
            raise RuntimeError(f"clone {name} ({root}): commit {head or r.stderr.strip()}, expected {want}")
        if d.returncode or dirty:
            raise RuntimeError(f"clone {name} ({root}): modified files {dirty.splitlines()[:5]}")
    return out


def short_host() -> str:
    return socket.gethostname().split(".")[0]


def require_host(node: str, what: str) -> None:
    """The step runs only on node ``node`` (sect. 7, 9, 10: fit B, ArcFace, R6 head)."""
    if short_host() != node.split(".")[0]:
        raise SystemExit(f"{what}: node {short_host()}, mandated {node}")


def loaded_modules() -> dict:
    """{path: sha256} of the modules imported under the repo (or worktree) root by this process and by the children:
    the log of ``conf_run.py`` if present (``CONF_IMPORT_LOG``), plus ``sys.modules``. v8: a module whose path lies
    under the root but that RESOLVES outside (worktree link) is an ERROR, except the clones of ``EXTERNAL_CLONES``
    (recorded as ``<clone>/<path in the clone>``, commit checked by ``external_clones``) and the installed libraries
    of the venvs (``site-packages``: not project code, like the container packages)."""
    log = os.environ.get("CONF_IMPORT_LOG")
    paths = set()
    if log and Path(log).exists():
        paths |= {x for x in Path(log).read_text().split("\n") if x}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f:
            paths.add(str(Path(f).absolute()))
    root, rroot = str(REPO), REPO.resolve()
    clones = {n: (REPO / n).resolve() for n in EXTERNAL_CLONES}
    out, bad = {}, []
    for f in sorted(paths):
        if not f.endswith(".py") or not (f == root or f.startswith(root + os.sep)) or not Path(f).exists():
            continue
        if "site-packages" in Path(f).parts or "dist-packages" in Path(f).parts:
            continue
        r = Path(f).resolve()
        if r.is_relative_to(rroot):
            out[str(r.relative_to(rroot))] = sha256(r)
            continue
        name = next((n for n, c in clones.items() if r.is_relative_to(c)), None)
        if name is None:
            bad.append(f"{f} -> {r}")
            continue
        out[f"{name}/{r.relative_to(clones[name])}"] = sha256(r)
    if bad:
        raise RuntimeError(f"modules under the repo that resolve outside, not in EXTERNAL_CLONES: {bad[:5]}")
    return out


def check(cond: bool, what: str, errors: list) -> None:
    if not cond:
        errors.append(what)


def verify(s: dict) -> dict:
    """The checks of sect. 11 that the spec requires; a single mismatch -> RuntimeError. Returns the report."""
    err, rep = [], {"spec": s["_path"], "freeze": bool(s.get("freeze"))}
    rep["code"] = frozen_code(s)                                           # v7: frozen commit, clean tree
    rep["external_clones"] = external_clones()                             # v8: diffusion-net at its commit
    det = s.get("detector", {})
    for f, h in det.get("weights_sha256", {}).items():                     # detector weights (also in the acceptance tests)
        p = Path.home() / ".insightface" / "models" / "buffalo_l" / f
        got = sha256(p) if p.exists() else "assente"
        rep.setdefault("detector_weights", {})[f] = got
        check(got == h, f"detector weights {f}: {got}", err)
    arms = {**s.get("columns", {}).get("models", {}), **(s.get("columns", {}).get("desc_models") or {})}
    for arm, m in arms.items():                                            # checkpoints of the seeds and of C3M (sect. 9)
        if m.get("checkpoint_sha256"):
            p = rp(m["checkpoint"])
            got = sha256(p) if p.exists() else "assente"
            rep.setdefault("checkpoints", {})[arm] = got
            check(got == m["checkpoint_sha256"], f"checkpoint {arm}: {got}", err)
    if s.get("freeze"):
        sys.path.insert(0, str(THIS))
        import ava_calib
        import ava_freeze
        for f, h in MANIFESTS.items():
            got = sha256(REPO / f)
            rep.setdefault("manifests", {})[f] = got
            check(got == h, f"manifest {f}: {got}", err)
        if not err:                                                        # the manifests before the fingerprints
            ava_freeze.verify_frozen()
            ava_freeze.verify_frozen_supp()
            ava_calib.verify_calib()
            rep["verify_frozen"] = rep["verify_frozen_supp"] = rep["verify_calib"] = "equal"
        for key, h in s.get("data_sha256", {}).items():                   # template.npz, corr/ava256.npz
            got = sha256(rp(key))
            rep.setdefault("data", {})[key] = got
            check(got == h, f"{key}: {got}", err)
        fr = json.loads(rp(s["frame_file"]).read_text())
        check(all(fr[k] == s["frame"][k] for k in ("u", "R", "t")), "spec frame different from frame.json", err)
        sp = json.loads((REPO / "experiments/ava256/split.json").read_text())
        check(sorted(s["subjects"]) == sorted(sp["evaluation_view_ids"]), "spec subjects != evaluated", err)
        check(sorted(s["template"]["subjects"]) == sorted(sp["calibration_view_ids"]),
              "spec template != calibration", err)
        check(sorted(s["head"]["subjects"]) == sorted(sp["calibration_view_ids"]), "R6 block != calibration", err)
    rep["errors"] = err
    if err:
        raise RuntimeError(f"checks of sect. 11 failed: {err}")
    return {**rep, "modules_sha256": loaded_modules(), **stamp()}


def versions(s: dict) -> dict:
    """Detector versions (MICA venv) against the spec; a mismatch -> RuntimeError."""
    import importlib.metadata as md
    want = s.get("detector", {}).get("versions", {})
    got = {k: md.version(k) for k in want}
    if got != want:
        raise RuntimeError(f"detector versions {got}, expected {want}")
    return {"versions": got, **stamp()}


def script_sha() -> dict:
    return {f: sha256(REPO / f) for f in SCRIPTS}


def collected_modules(s: dict) -> dict:
    """Union of the modules recorded by ``conf_run.py`` in ``<evidence>/modules/*.json`` (a whole acceptance test): {path:
    sha256}; the same file with two different sha values is an error."""
    out = {}
    for p in sorted((evidence(s) / "modules").glob("*.json")):
        for f, h in json.loads(p.read_text())["modules_sha256"].items():
            if out.get(f, h) != h:
                raise RuntimeError(f"{f}: two different sha256 values across the steps ({p.name})")
            out[f] = h
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("verify", "versions", "sha", "host", "modules"))
    p.add_argument("--spec", type=Path, default=None)
    p.add_argument("--role", default="")
    a = p.parse_args()
    if a.step == "sha":
        print(json.dumps(script_sha(), indent=1))
        return
    s = load(a.spec)
    if a.step == "host":
        require_host(s["nodes"][a.role], a.role)
        print(f"[conf] node {short_host()} = {s['nodes'][a.role]} ({a.role})", flush=True)
        return
    if a.step == "modules":
        m = collected_modules(s)
        atomic_json(evidence(s) / "modules_union.json", {"modules_sha256": m, "n": len(m), **stamp()})
        print(json.dumps(m, indent=1))
        return
    rep = verify(s) if a.step == "verify" else versions(s)
    atomic_json(evidence(s) / f"{a.step}.json", rep)
    print(f"[conf] {a.step} {s['name']}: OK {json.dumps(rep)[:400]}", flush=True)


if __name__ == "__main__":
    main()

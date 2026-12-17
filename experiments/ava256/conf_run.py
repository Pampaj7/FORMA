#!/usr/bin/env python3
"""Ava-256, confirmatory test (v7): launches a script of the chain and records EVERY repo module it imports, also
in the child processes (``fork`` workers of the Pools), then writes their sha256 and, with ``CONF_FROZEN_COMMIT``, compares them
with the files of the frozen commit.

    <runner> experiments/ava256/conf_run.py <script.py> [arguments of the script]          (conf.sbatch, every Python step)

Recording: a finder at the head of ``sys.meta_path`` notes the path of every module found under the repo root
in the file ``CONF_IMPORT_LOG`` (one per job, in append mode: the ``fork`` children inherit the finder and the environment; the children
launched with ``subprocess`` go through here again, ``conf_embed.py``). At the end, even if the script exits with an error:
``<evidence>/modules/<script>-<job>-<pid>.json`` (spec from ``CONF_SPEC``) with the sha256 of the modules of the log
(``conf_common.loaded_modules``). With ``CONF_FROZEN_COMMIT``: every module must be tracked in git and equal to
its blob in the frozen commit (``git rev-parse <commit>:<path>`` against ``git hash-object``); a mismatch ->
exit 3 (the job stops) and the list of mismatches in the json. The list of sect. 11.1 is derived from these json files of an
acceptance test (``conf_common.py modules``).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import runpy
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
# one log per step (pid of the first conf_run.py); the children launched with subprocess inherit it from the environment
LOG = os.environ.setdefault("CONF_IMPORT_LOG", f"/tmp/forma_conf_imports_{os.environ.get('SLURM_JOB_ID', 'x')}_{os.getpid()}.txt")


class Tracer(importlib.abc.MetaPathFinder):
    """Notes the repo modules; loads nothing (returns None, the rest of ``sys.meta_path`` decides)."""

    def find_spec(self, name, path, target=None):
        try:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
        except Exception:  # noqa: BLE001  (the finder must never break an import)
            return None
        o = getattr(spec, "origin", None) if spec else None
        if o and o.startswith(str(REPO)) and o.endswith(".py"):
            with open(LOG, "a") as fh:              # path NOT resolved: conf_common.loaded_modules classifies it
                fh.write(str(Path(o).absolute()) + "\n")
        return None


def record(script: Path) -> list:
    """Writes the json of the modules; returns the mismatches from the frozen commit (empty if not checked)."""
    sys.path.insert(0, str(THIS))
    import conf_common as cc
    try:
        mods, bad = cc.loaded_modules(), []
    except RuntimeError as exc:                    # v8: module under the repo that resolves outside (not a listed clone)
        mods, bad = {}, [str(exc)]
    want = os.environ.get("CONF_FROZEN_COMMIT", "")
    if want:
        for f in mods:
            if f.split("/", 1)[0] in cc.EXTERNAL_CLONES:          # clones: commit and tree in conf_common.verify
                continue
            try:
                ref = cc.git("rev-parse", f"{want}:{f}")
            except RuntimeError:
                bad.append(f"{f}: not tracked in commit {want}")
                continue
            if cc.git("hash-object", f) != ref:
                bad.append(f"{f}: different from commit {want}")
    spec = os.environ.get("CONF_SPEC")
    if spec:
        s = cc.load(cc.rp(spec))
        cc.atomic_json(cc.evidence(s) / "modules" / f"{script.stem}-{os.environ.get('SLURM_JOB_ID', 'x')}-{os.getpid()}"
                       f".json", {"script": str(script), "argv": sys.argv[1:], "modules_sha256": mods,
                                  "frozen_commit": want or None, "mismatch": bad, **cc.stamp()})
    return bad


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: conf_run.py <script.py> [arguments]")
    sys.meta_path.insert(0, Tracer())
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    code = 0
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, file=sys.stderr)
    finally:
        bad = record(script)
    if bad:
        print(f"[conf-run] modules different from the frozen commit: {bad[:5]}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

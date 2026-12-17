#!/usr/bin/env python3
"""Frozen copy of the code of a streaming run: restarts and continuations execute the files of the first start.

    python3 v3_work/stream/slurm/code_snapshot.py make <repo> <dest>       (massive.sbatch, first start)
    python3 <dest>/v3_work/stream/slurm/code_snapshot.py verify <dest>     (massive.sbatch, restart or continuation)
    python3 <dest>/v3_work/stream/slurm/code_snapshot.py version <dest>    (code_version of the manifest)

<dest> has the shape of the repo: the code files (*.py, *.sh, *.sbatch tracked or not ignored by git) copied as they are
in the working tree, every other entry of their directories a symbolic link to the live repo (data, venv, diffusion-net,
experiments/runs ...): paths computed from __file__ (REPO_ROOT of common.py, sources.py, views.py ...) find the code
in the copy and the usual data. No .git: the code version is ``code_version`` of the manifest (commit, plus
"+changes" if a v3_work file differs from the commit, the rule of producer.py), which massive.sbatch passes to the
producers (FORMA_CODE_VERSION, in the recipe of every shard). ``MANIFEST.json`` (commit, files differing from the commit,
sha256 per file) is written last and the copy is built aside and renamed: it exists only if it is complete.
``.gitignore`` with '*' (under experiments/runs git would show the .json files). Stdlib only: runs outside the container.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

PATTERNS = ("*.py", "*.sh", "*.sbatch")
OWN = (".gitignore", "MANIFEST.json")      # written here in the root: never links (they would be written into the live repo)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True, timeout=300).stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(repo: Path, dest: Path) -> dict:
    repo, dest = repo.resolve(), dest.parent.resolve() / dest.name
    files = sorted({f for f in git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                                   *PATTERNS).split("\0") if f and (repo / f).is_file()})
    head = git(repo, "rev-parse", "HEAD").strip()
    st = git(repo, "status", "--porcelain", "-z", "--untracked-files=all", "--", *PATTERNS)
    dirty = sorted({e[3:] for e in st.split("\0") if len(e) > 3} & set(files))
    dirs = {""}
    for f in files:
        p = os.path.dirname(f)
        while p and p not in dirs:
            dirs.add(p)
            p = os.path.dirname(p)
    tmp = dest.with_name(f".{dest.name}.tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    fs, links = set(files), 0
    for d in sorted(dirs, key=lambda x: (x.count("/"), x)):
        (tmp / d).mkdir(parents=True, exist_ok=True)
        for e in sorted(os.listdir(repo / d)):
            rel = f"{d}/{e}" if d else e
            # no .git, no __pycache__ (python writes the .pyc files into the copy), nor the copy itself
            if rel in dirs or rel in fs or rel in (".git",) + OWN or e == "__pycache__" \
                    or str(repo / rel) in (str(dest), str(tmp)):
                continue
            os.symlink(repo / rel, tmp / rel)
            links += 1
    sums = {}
    for f in files:
        if (tmp / f).is_symlink():
            raise SystemExit(f"[code] ERROR: {tmp / f} is a link, the copy would write into the live repo")
        shutil.copy2(repo / f, tmp / f)
        sums[f] = sha256(tmp / f)
    man = {"repo": str(repo), "head": head,
           "code_version": head + ("+changes" if any(f.startswith("v3_work/") for f in dirty) else ""),
           "dirty": dirty, "patterns": list(PATTERNS), "files": len(files), "links": links,
           "bytes": sum((tmp / f).stat().st_size for f in files), "time": time.strftime("%F %T"),
           "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID", ""), "sha256": sums}
    for name in OWN:
        if (tmp / name).is_symlink() or (tmp / name).exists():
            raise SystemExit(f"[code] ERROR: {tmp / name} already exists")
    (tmp / ".gitignore").write_text("*\n")
    (tmp / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    if dest.exists():                  # incomplete copy of an interrupted first start (without manifest)
        shutil.rmtree(dest)
    os.rename(tmp, dest)
    return man


def verify(dest: Path) -> tuple[dict, list[str]]:
    """Files of the copy that differ from the manifest (missing, link in place of the copy, different sha256)."""
    man = json.loads((dest / "MANIFEST.json").read_text())
    bad = [f for f, h in man["sha256"].items()
           if (dest / f).is_symlink() or not (dest / f).is_file() or sha256(dest / f) != h]
    return man, bad


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in ("make", "verify", "version") or (sys.argv[1] == "make") != (len(sys.argv) == 4):
        raise SystemExit(__doc__.split("\n\n")[1])
    if sys.argv[1] == "make":
        man = make(Path(sys.argv[2]), Path(sys.argv[3]))
        print(f"[code] copy of {man['files']} files ({man['bytes'] / 2 ** 20:.1f} MiB) and {man['links']} links to the repo, "
              f"commit {man['code_version']}" + (f" ({len(man['dirty'])} files differing from the commit)" if man["dirty"] else "")
              + f" -> {sys.argv[3]}", flush=True)
    elif sys.argv[1] == "verify":
        man, bad = verify(Path(sys.argv[2]))
        if bad:
            raise SystemExit(f"[code] ERROR: {len(bad)} files of {sys.argv[2]} differ from the manifest: {bad[:10]}")
        print(f"[code] {sys.argv[2]}: {len(man['sha256'])} files identical to the manifest (commit {man['code_version']}, "
              f"copy of {man['time']}, job {man['job']})", flush=True)
    else:
        print(json.loads((Path(sys.argv[2]) / "MANIFEST.json").read_text())["code_version"])


if __name__ == "__main__":
    main()

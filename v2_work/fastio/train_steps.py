#!/usr/bin/env python
"""The v1 trainer with a FIXED NUMBER OF STEPS, with block staging and operators from the pre-pass.

Next to train_fast.py, which stays unchanged: without ``--total-steps`` this file calls
``train_fast.main()`` and nothing else. Plan and motivations in experiments/data_scale/PLAN.md.

Own flags (everything else goes to train_fast.py and from there to the v1 trainer, recipe unchanged):
    --total-steps T        total optimization steps (0 = usual behaviour)
    --steps-per-epoch S    steps per "epoch" (granularity of log, online eval, scheduler and
                           checkpoint). 0 = the natural length of the v1 epoch on the training
                           subjects. The epochs become ceil(T/S); the last one is truncated at T.
    --split-json J         EXPLICIT split {"train": [...], "heldout": [...]} in place of
                           ``rebuild_subject_split``, which would recompute the split on the union
                           of the subjects of the view (adding identities would move into
                           training subjects that are test subjects today). Mandatory with --data-spec.
    --frozen-heldout F     experiments/data_scale/heldout_frozen.json: the run stops if a training
                           subject is in that list
    --data-spec D          block data, JSON:
                             {"views": [dir with operators already computed],
                              "tars": [shards of gen_ict_shard.py], "geom_dirs": [dir V/F],
                              "labels": [kept labels] | null,
                              "convention": "areanorm" | "robust_area1",
                              "n_blocks": K, "block_seed": 0}
                           The training subjects are split into K blocks (permutation with
                           block_seed); each block is prepared on --stage-root (symlinks for the
                           views, ``experiments/data_scale/prepass_ops.py`` for tar and geometry), put
                           in the RAM cache of train_fast (``CachedDataset``) and trained for
                           ceil(epochs/K) epochs, while the next block is prepared in a
                           separate process. The subjects of the online eval are prepared
                           only once and stay resident.
                           Optional keys, all OFF by default:
                             "label_groups": {"rexprA": ["rexpr1", ...], ...} topology labels
                               merged into groups (the v1 sampler draws one label
                               at a time, hence the expression fraction per new subject is
                               n_expr_groups / n_labels; with 6 topologies and 2 groups = 25%);
                             "canon": {"bfm": [[3x3]]} per-domain frame canonicalization,
                               applied to the geometry BEFORE the operators (pre-pass): it requires
                               that domain to come from geometry or tar, not from a view;
                             "aug": {"rot_deg": a, "reflect_p": p} random rotation (uniform
                               axis, angle <= a) and reflection x->-x with probability p of the
                               vertices of the training subjects only. Like the perturbations of the
                               recipe, it touches only the xyz channel: the operators are not
                               recomputed (with the reflection the chirality of the gradients does not
                               follow: it must be declared if it is turned on).
    --gt-keep-scale        reads D_orig AS IT IS in the file: replaces ``load_gt_distance_matrix``,
                           which divides every entry by the global maximum of the matrix. Needed with
                           datasets/ICT_SCALE/gt_joint_bfm_ict.npz, which is already at the scale of the GT in use
                           (BFM block as in the joint model, maximum 0.834; ICT block divided by the maximum
                           of ICT-5000, hence maximum 1.186): without it, EVERY distance, BFM included, would be
                           divided by 1.186. It coincides with the v1 reading only if the maximum of the file is
                           exactly 1 (true for JOINT_BFM_ICT/gt_matrix.npz). A guard stops the run if
                           the GT manifest declares maximum > 1 and the flag is missing.
    --lr-steps "N:lr,..."   lr at fixed steps (from step N+1), in place of ReduceLROnPlateau. The large run uses
                           81747:5e-5, the halving of the joint model <job> measured on its log.
    --train-threads K      torch threads of the training: with the pre-pass in parallel on the same cores it must be
                           limited (smoke S1: 35 s/step instead of 0.75 without limit)
    --plateau-patience P   patience of ReduceLROnPlateau in epochs (alternative to --lr-steps).
                           In the data-spec also: "tar_index": <shards>/index.npz (reading of the tars by
                           offset, cache_budget.py index); "pin_domains": ["bfm"] (subjects of those domains in
                           every block) and "domain_step_share": {"bfm": 0.09} (fraction of the steps).
    --stage-root R         root on /tmp (RAM: counts against --mem)
    --prepass-proc P       pre-pass processes (default 16)
    --domain-blocked       enters the patches of v2_work/train_v2 (single-domain batches,
                           GT with NaN outside the block); --eval_domain as there

What stays identical by construction: model, loss, optimizer, scheduler, augmentation,
sampling of the meshes per subject, online eval, checkpoint. Only WHICH subjects
each epoch receives changes (``_train_epoch`` is called with a subset of S*batch subjects of the
resident block) and where the samples come from. With a single block, natural S and T multiple
of S, the epoch function receives the same list of subjects as v1: the run is that of v1.

    experiments/run.sh v2_work/fastio/train_steps.py --total-steps 105600 --split-json split.json \
        --frozen-heldout experiments/data_scale/heldout_frozen.json --data-spec spec.json \
        --stage-root /tmp/$SLURM_JOB_ID/stage --prepass-proc 24 \
        --cache-residency ram --frame current --data_dir /tmp/$SLURM_JOB_ID/stage ... (v1 recipe)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "v2_work/train_v2"))

import train_fast  # noqa: E402  (puts robustness and fast_data on the path)

PREPASS = REPO_ROOT / "experiments/data_scale/prepass_ops.py"
STATE: dict = {"steps": 0}


# --- block data -----------------------------------------------------------------------------

def _split_name(name: str) -> tuple[str, str]:
    sid, label = name[:-4].split("_GTready_", 1)
    return sid, label


def collect_sources(spec: dict) -> dict[str, tuple[str, str]]:
    """file name -> (type, source) for each mesh of the spec, filtered by label."""
    labels = set(spec["labels"]) if spec.get("labels") else None
    out: dict[str, tuple[str, str]] = {}

    def add(name: str, kind: str, src: str) -> None:
        if not name.endswith(".npz") or "_GTready_" not in name:
            return
        if labels is not None and _split_name(name)[1] not in labels:
            return
        if name in out:
            raise SystemExit(f"{name} appears in two sources: {out[name][1]} and {src}")
        out[name] = (kind, src)

    for d in spec.get("views", []):
        for n in sorted(os.listdir(d)):
            add(n, "view", str(Path(d) / n))
    if spec.get("tars") and spec.get("tar_index"):
        # one read of the index instead of 200 tar scans (~34 min cold on shared storage)
        with np.load(spec["tar_index"]) as z:
            tar_names, tar_id, names = [str(x) for x in z["tars"]], z["tar_id"], z["names"]
        wanted_tars = {Path(t).name: str(t) for t in spec["tars"]}
        missing = sorted(set(wanted_tars) - set(tar_names))
        if missing:
            raise SystemExit(f"tar_index {spec['tar_index']}: missing {missing[:3]}")
        for n, i in zip(names, tar_id):
            t = tar_names[int(i)]
            if t in wanted_tars:
                add(str(n), "tar", wanted_tars[t])
    else:
        for t in spec.get("tars", []):
            with tarfile.open(t) as tar:
                for n in tar.getnames():
                    add(n, "tar", str(t))
    for d in spec.get("geom_dirs", []):
        for n in sorted(os.listdir(d)):
            add(n, "geom", str(Path(d) / n))
    return out


class BlockedDataset:
    """Surface of GTReadyDatasetNPZ (``files``, ``__len__``, ``__getitem__``) over blocks.

    ``files`` is the COMPLETE and sorted list of all meshes (it serves the map of subjects,
    topologies and GT, which the trainer builds once). In memory there is only the resident
    block plus the online eval set; asking for a sample outside both is an
    error, not a silent load from disk.
    """

    def __init__(self, sources: dict[str, tuple[str, str]], cfg: dict) -> None:
        self.files = sorted(sources)
        self.sources = sources
        self.cfg = cfg
        self._pos = {n: i for i, n in enumerate(self.files)}
        self._parts: list = []        # [(CachedDataset, {global_idx: local_idx}), ...]
        self.resident_block = -1

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        for ds, local in self._parts:
            j = local.get(int(idx))
            if j is not None:
                sample = ds[j]
                aug = self.cfg.get("aug")
                if aug and _split_name(self.files[int(idx)])[0] in self.cfg["train_set"]:
                    sample = dict(sample)
                    sample["verts"] = augment_verts(sample["verts"], aug, self.cfg["aug_rng"])
                return sample
        raise KeyError(f"{self.files[int(idx)]}: not in the resident block "
                       f"({self.resident_block}) nor in the online eval")

    # staging ------------------------------------------------------------------------------
    def stage(self, names: list[str], dest: Path, wait: bool = True):
        """Flat view in ``dest``: symlinks for the views, pre-pass for tar and geometry."""
        dest.mkdir(parents=True, exist_ok=True)
        need_tars, need_geom, subjects = set(), set(), set()
        canon = self.cfg.get("canon") or {}
        for n in names:
            kind, src = self.sources[n]
            if kind == "view" and domain_of_name(n) in canon:
                raise SystemExit(f"canon for {domain_of_name(n)}: {n} comes from a view with operators "
                                 "already computed; geometry or tar are needed (geom_dirs/tars)")
            if kind == "view":
                p = dest / n
                if not p.exists():
                    p.symlink_to(Path(src).resolve())
            else:
                (need_tars if kind == "tar" else need_geom).add(src if kind == "tar" else str(Path(src).parent))
                subjects.add(_split_name(n)[0])
        if not subjects:
            return None
        subj_file = dest.parent / f"{dest.name}.subjects.txt"
        subj_file.write_text("\n".join(sorted(subjects)) + "\n")
        labels = ",".join(self.cfg["labels"]) if self.cfg.get("labels") else ""
        cmd = [sys.executable, str(PREPASS), "--compress", "--out-dir", str(dest), "--subjects", str(subj_file),
               "--convention", self.cfg.get("convention", "areanorm"),
               "--n-proc", str(self.cfg["prepass_proc"])]
        if need_tars:
            cmd += ["--tars", *sorted(need_tars)]
        if need_geom:
            cmd += ["--geom-dirs", *sorted(need_geom)]
        if labels:
            cmd += ["--labels", labels]
        if canon:
            cmd += ["--transform", json.dumps(canon)]
        if self.cfg.get("tar_index") and need_tars:
            cmd += ["--tar-index", str(self.cfg["tar_index"])]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        log = open(dest.parent / f"{dest.name}.prepass.log", "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        if wait:
            self.finish(proc, dest)
            return None
        return proc

    def finish(self, proc, dest: Path) -> None:
        if proc is None:
            return
        t0 = time.time()
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"pre-pass of {dest} failed (rc={rc}), log in {dest.parent / (dest.name + '.prepass.log')}")
        print(f"[steps] pre-pass {dest.name} ready (waited {time.time() - t0:.0f}s)", flush=True)

    def block_gib(self, dest: Path, names: list[str]) -> tuple[float, str]:
        """Exact GiB of the block cache, in seconds instead of ~25 minutes.

        Reading the headers of all 20,000 files (run <job>) kept the GPU idle 22-26 min at every
        block change. Now: meshes of the tars from the index (n, m, edges), with the formula that turned out
        IDENTICAL to the headers in every measurement (smoke S4 31.172/31.930, run 156.870/157.248 GiB); views
        from the headers, only once (the BFM views are the same in every block). Sample check:
        200 files of the tars against their headers, every block; a mismatch stops the run.
        """
        sys.path.insert(0, str(REPO_ROOT / "experiments/data_scale"))
        from cache_budget import load_index, npz_sample_bytes, predicted_bytes
        if "view_bytes" not in self.cfg and self.cfg.get("view_bytes_json"):
            self.cfg["view_bytes"] = {k: int(v) for k, v in json.loads(Path(self.cfg["view_bytes_json"]).read_text()).items()}
            print(f"[steps] bytes of the views from {self.cfg['view_bytes_json']} ({len(self.cfg['view_bytes'])} files)", flush=True)
        vb = self.cfg.setdefault("view_bytes", {})
        tar_names = [n for n in names if self.sources[n][0] == "tar"]
        if tar_names and "index" not in self.cfg:
            idx = load_index(Path(self.cfg["tar_index"]))
            self.cfg["index"] = (idx, {str(n): i for i, n in enumerate(idx["names"])})
        total, check = 0, "no file from the tars"
        for n in names:
            if self.sources[n][0] == "tar":
                idx, pos = self.cfg["index"]
                i = pos[n]
                total += predicted_bytes(int(idx["n"][i]), int(idx["m"][i]), int(idx["E"][i]))
            else:
                if n not in vb:
                    vb[n] = npz_sample_bytes(dest / n)
                total += vb[n]
        if tar_names:
            idx, pos = self.cfg["index"]
            rng = np.random.default_rng(len(names))
            probe = [tar_names[int(j)] for j in rng.choice(len(tar_names), min(200, len(tar_names)), replace=False)]
            bad = [n for n in probe if npz_sample_bytes(dest / n)
                   != predicted_bytes(int(idx["n"][pos[n]]), int(idx["m"][pos[n]]), int(idx["E"][pos[n]]))]
            if bad:
                raise SystemExit(f"{dest.name}: the prediction from the index does not match the headers for {bad[:3]}")
            check = f"index = header on {len(probe)} sampled files"
        return total / 2 ** 30, check

    def predicted_gib(self, names: list[str]):
        """(prediction from the index, exact from the headers) for the meshes that come from the tars: verifies the
        formula that cache_budget.py uses for the 40 blocks before they exist."""
        if not self.cfg.get("tar_index"):
            return None
        sys.path.insert(0, str(REPO_ROOT / "experiments/data_scale"))
        from cache_budget import load_index, npz_sample_bytes, predicted_bytes
        if "index" not in self.cfg:
            idx = load_index(Path(self.cfg["tar_index"]))
            self.cfg["index"] = (idx, {str(n): i for i, n in enumerate(idx["names"])})
        idx, pos = self.cfg["index"]
        tar_names = [n for n in names if self.sources[n][0] == "tar"]
        if not tar_names:
            return None
        pred = sum(predicted_bytes(int(idx["n"][pos[n]]), int(idx["m"][pos[n]]), int(idx["E"][pos[n]]))
                   for n in tar_names)
        dest = self.cfg["current_dest"]
        exact = sum(npz_sample_bytes(dest / n) for n in tar_names)
        return pred / 2 ** 30, exact / 2 ** 30

    def load(self, dest: Path, names: list[str]):
        self.cfg["current_dest"] = dest
        from fast_data import CachedDataset
        c = self.cfg
        missing = [n for n in names if not (dest / n).exists()]
        if missing:
            raise SystemExit(f"{dest}: {len(missing)} meshes missing after the pre-pass (first {missing[0]})")
        t0 = time.time()
        gib, check = self.block_gib(dest, names)
        print(f"[steps] {dest.name}: {len(names)} samples, cache {gib:.1f} GiB (index for the tars, headers "
              f"for the views; {check}; cap {c['cache_max_gb']:.0f} GiB, {time.time() - t0:.0f}s)", flush=True)
        if gib > c["cache_max_gb"]:
            raise SystemExit(f"{dest.name}: cache {gib:.1f} GiB > --cache-max-gb {c['cache_max_gb']:.0f}: "
                             "more blocks or a higher cap")
        # the fast_data check projects from the FIRST sample only: the one above replaces it
        ds = CachedDataset(dest, workers=c["cache_workers"], residency=c["cache_residency"],
                           device=c["device"], max_gb=float("inf"))
        local = {self._pos[n]: j for j, n in enumerate(ds.files) if n in self._pos}
        return ds, local


def exact_cache_gib(dest: Path, names: list[str]) -> float:
    """GiB of the block cache, EXACT: shapes from the npy headers of ALL the files (cache_budget.py).

    The previous version sampled with linspace over the sorted list: the step aligned with the
    topologies and almost always picked up60k (up to 420 GB projected against ~219 GiB real).
    """
    sys.path.insert(0, str(REPO_ROOT / "experiments/data_scale"))
    from cache_budget import npz_sample_bytes
    return sum(npz_sample_bytes(dest / n) for n in names) / 2 ** 30


def _cgroup_dir() -> Path | None:
    """Memory cgroup of the JOB (the one on which Slurm applies --mem), v1 or v2."""
    try:
        for line in open("/proc/self/cgroup"):
            _, ctrl, path = line.strip().split(":", 2)
            if ctrl in ("memory", ""):
                for base in (Path("/sys/fs/cgroup/memory"), Path("/sys/fs/cgroup")):
                    p = base / path.lstrip("/")
                    # climb up to job_<id>: the --mem limit is there, not on the step or on the task
                    while p != base and not p.name.startswith("job_"):
                        p = p.parent
                    if p.name.startswith("job_") and p.exists():
                        return p
    except OSError:
        pass
    return None


def mem_log(what: str) -> None:
    """RSS of the process and memory of the job cgroup (current and peak) in one log line."""
    rss = float("nan")
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) / 2 ** 20
    cg, cur, peak = _cgroup_dir(), float("nan"), float("nan")
    if cg is not None:
        for f, var in (("memory.usage_in_bytes", "cur"), ("memory.current", "cur"),
                       ("memory.max_usage_in_bytes", "peak"), ("memory.peak", "peak")):
            q = cg / f
            if q.exists():
                v = int(q.read_text().split()[0]) / 2 ** 30
                if var == "cur":
                    cur = v
                else:
                    peak = v
    print(f"[mem] {what}: process RSS {rss:.1f} GiB, job cgroup {cur:.1f} GiB (peak {peak:.1f})", flush=True)


def malloc_trim() -> None:
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def partition_blocks(train: list[str], spec: dict) -> list[list[str]]:
    """Blocks of training subjects. Used by the trainer and by cache_budget.py (same partition).

    The ``pin_domains`` domains (e.g. BFM, few subjects) are in EVERY block: without this, 392 BFM
    subjects out of 54,000 would have 0.7% of the steps and only in their block. The others are permuted with
    ``block_seed`` and distributed in stripes.
    """
    rng = np.random.default_rng(int(spec.get("block_seed", 0)))
    pinned_dom = set(spec.get("pin_domains") or [])
    pinned = sorted(s for s in train if domain_of_name(s + "_GTready_x.npz") in pinned_dom)
    rest = [s for s in train if s not in set(pinned)]
    K = int(spec.get("n_blocks", 1))
    if not spec.get("stratify_blocks"):
        perm = rng.permutation(np.array(rest, dtype=object)).tolist()
        return [sorted(perm[k::K] + pinned) for k in range(K)]
    # stratified by domain (runs with GNM): each domain permuted and distributed in stripes on its
    # own, so every block has the same number of subjects per domain (+-1). With the stripe on the
    # mixed permutation the GNM per block would vary by ~+-15 around ~217, below the 210 needed
    # for an epoch (no subject twice in the same epoch).
    blocks: list[list[str]] = [list(pinned) for _ in range(K)]
    for dom in sorted({domain_of_name(s + "_GTready_x.npz") for s in rest}):
        pool = sorted(s for s in rest if domain_of_name(s + "_GTready_x.npz") == dom)
        perm = rng.permutation(np.array(pool, dtype=object)).tolist()
        for k in range(K):
            blocks[k] += perm[k::K]
    return [sorted(b) for b in blocks]


def domain_of_name(name: str) -> str:
    num = int(name.split("_GTready_")[0][2:])
    if 100000 <= num < 200000:          # GNM Head, as train_v2.GNM_RANGE
        return "gnm"
    return "bfm" if num < 1000 else ("ict" if num >= 10000 else "flame")


def augment_verts(V, aug: dict, rng: np.random.Generator):
    """Random rotation (uniform axis, angle <= rot_deg) and reflection x->-x, on the vertices only."""
    import torch
    R = np.eye(3)
    a = float(aug.get("rot_deg", 0.0))
    if a > 0:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        th = np.deg2rad(rng.uniform(-a, a))
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    if rng.uniform() < float(aug.get("reflect_p", 0.0)):
        R = R @ np.diag([-1.0, 1.0, 1.0])
    return V @ torch.as_tensor(R.T, dtype=V.dtype, device=V.device)


def install_label_groups(groups: dict) -> dict:
    """Merges topology labels (e.g. rexpr1..4 -> rexprA) into the name that the trainer reads."""
    import robustness.data_utils as du
    import robustness.train_runner as tr
    # two forms: {group: [labels]} for all domains, or {"by_domain": {domain: {...}}}
    if "by_domain" in groups:
        inv_dom = {d: {lab: g for g, labs in gr.items() for lab in labs} for d, gr in groups["by_domain"].items()}
    else:
        inv_dom = {None: {lab: g for g, labs in groups.items() for lab in labs}}
    inv = inv_dom.get(None, {})
    orig = du.infer_topology_label_from_name

    def infer(name, subject_id):
        lab = orig(name, subject_id)
        table = inv_dom.get(domain_of_name(str(subject_id) + "_GTready_x.npz"), inv)
        return table.get(lab, lab)
    du.infer_topology_label_from_name = infer
    tr.infer_topology_label_from_name = infer
    print(f"[steps] label groups: {groups}", flush=True)
    return inv


def install_gt_keep_scale() -> None:
    """``load_gt_distance_matrix`` without the division by the maximum (same reading of the names)."""
    import robustness.train_runner as tr
    from intrinsic_utils import SUBJECT_RE_4DIGIT, extract_subject_id

    def load(path, subject_re=SUBJECT_RE_4DIGIT, dtype=np.float32):
        pack = np.load(path, allow_pickle=True)
        D = pack["D_orig"].astype(dtype)
        name_to_idx = {}
        for i, n in enumerate(pack["names"]):
            n = n.decode("utf-8", errors="ignore") if isinstance(n, bytes) else n
            sid = extract_subject_id(str(n), subject_re=subject_re)
            if sid is not None:
                name_to_idx[sid] = i
        if not name_to_idx:
            raise RuntimeError(f"Could not parse subject ids from names in {path}")
        print(f"[steps] GT at unchanged scale {Path(path).name}: {D.shape}, "
              f"max={float(np.nanmax(D)):.4f} (no division)", flush=True)
        return D, name_to_idx
    tr.load_gt_distance_matrix = load


# --- trainer patch --------------------------------------------------------------------------

class _Fwd:
    """Forwards every attribute to ``target`` except those overridden (as train_v2._Fwd)."""

    def __init__(self, target, **overrides):
        self._target, self._overrides = target, overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)


def epoch_subset(pool: list[str], steps: int, batch: int, seed: int, domain_blocked: bool,
                 share: dict | None = None) -> list[str]:
    """``steps * batch`` subjects of the block, which v1 will turn into exactly ``steps`` batches.

    Permutation seeded per epoch, cyclic if the block has fewer subjects than those requested
    (a subject does not appear twice in the same epoch as long as the block suffices). With
    single-domain batching each domain receives a multiple of ``batch`` subjects, with
    steps split in proportion to the subjects of the domain, or according to ``share``
    ({domain: fraction of the steps}, the domains not listed split the rest proportionally),
    with the largest remainder method: train_v2
    truncates each domain to the multiple of ``batch``, and without this the epoch would do fewer steps.
    """
    rng = np.random.default_rng(seed)
    if not domain_blocked:
        groups = {"": list(pool)}
        alloc = {"": steps}
    else:
        from train_v2 import domain_of
        groups = {}
        for s in pool:
            groups.setdefault(domain_of(s), []).append(s)
        share = {d: float(f) for d, f in (share or {}).items() if d in groups}
        rest = [d for d in groups if d not in share]
        n_rest = sum(len(groups[d]) for d in rest)
        quota = {d: steps * f for d, f in share.items()}
        quota.update({d: steps * (1 - sum(share.values())) * len(groups[d]) / max(n_rest, 1) for d in rest})
        alloc = {d: int(q) for d, q in quota.items()}
        for d in sorted(quota, key=lambda d: quota[d] - alloc[d], reverse=True)[: steps - sum(alloc.values())]:
            alloc[d] += 1
    out = []
    for d in sorted(groups):
        n_need = alloc[d] * batch
        if n_need == 0:
            continue
        perm = rng.permutation(np.array(sorted(groups[d]), dtype=object)).tolist()
        out += (perm * math.ceil(n_need / len(perm)))[:n_need]
    if len(set(out)) != len(out):
        # a subject repeated in the same epoch: v1 would treat it as two distinct subjects
        # in the same batch only if they fell together, but the GT would have a misplaced 0 diagonal
        raise SystemExit(f"block too small: {len(set(out))} subjects for {len(out)} slots; "
                         "reduce --steps-per-epoch or the blocks")
    return sorted(out)


def natural_steps(train_subjects: list[str], batch: int, domain_blocked: bool) -> int:
    """Steps of a v1 epoch on the same subjects (chunks with at least 2 subjects)."""
    if domain_blocked:
        from train_v2 import domain_of
        counts: dict[str, int] = {}
        for s in train_subjects:
            counts[domain_of(s)] = counts.get(domain_of(s), 0) + 1
        return sum(n // batch for n in counts.values())
    n = len(train_subjects)
    return n // batch + (1 if n % batch >= 2 else 0)


def install(known: argparse.Namespace) -> None:
    import robustness.data_utils as du
    import robustness.train_runner as tr

    cfg: dict = {}
    orig_parse, orig_split, orig_epoch = tr.parse_args, tr.rebuild_subject_split, tr._train_epoch

    def parse_args():
        args = orig_parse()
        cfg["args"] = args
        cfg["epochs_cli"] = int(args.epochs)
        return args
    tr.parse_args = parse_args

    frozen = set()
    if known.frozen_heldout:
        fz = json.loads(Path(known.frozen_heldout).read_text())
        frozen = set(fz["bfm"]) | set(fz["ict_view"]) | set(fz.get("gnm", []))
    split = json.loads(Path(known.split_json).read_text()) if known.split_json else None

    if split is not None and split.get("online_eval"):
        fixed_online = list(split["online_eval"])

        def select_online(eval_subjects, max_subjects_eval_train, seed):
            missing = sorted(set(fixed_online) - {str(s) for s in eval_subjects})
            if missing:
                raise SystemExit(f"explicit online eval: {missing[:3]} are not held out in this run")
            print(f"[steps] explicit online eval ({len(fixed_online)} subjects, from the split): "
                  f"{fixed_online[:4]}...", flush=True)
            return list(fixed_online)
        tr._select_online_eval_subjects = select_online

    def rebuild_subject_split(subjects, eval_fraction, seed, max_subjects):
        if split is None:
            train, held = orig_split(subjects=subjects, eval_fraction=eval_fraction,
                                     seed=seed, max_subjects=max_subjects)
        else:
            have = set(subjects)
            train = sorted(s for s in split["train"] if s in have)
            held = sorted(s for s in split["heldout"] if s in have)
            if set(train) & set(held):
                raise SystemExit("split-json: subjects both in train and in heldout")
            print(f"[steps] explicit split {known.split_json}: train={len(train)} heldout={len(held)} "
                  f"(outside the split: {len(have) - len(train) - len(held)})", flush=True)
        leak = sorted(set(train) & frozen)
        if leak:
            raise SystemExit(f"HELD-OUT GUARD: {len(leak)} frozen test subjects in training "
                             f"(first {leak[0]}), see {known.frozen_heldout}")
        if frozen:
            print(f"[steps] held-out guard OK: none of the {len(frozen)} frozen subjects is in training",
                  flush=True)
        args = cfg["args"]
        B = int(args.batch_subjects)
        S = int(known.steps_per_epoch) or natural_steps(train, B, known.domain_blocked)
        epochs = math.ceil(int(known.total_steps) / S)
        if int(args.save_every) >= cfg["epochs_cli"]:
            args.save_every = epochs          # the recipe saves only the last epoch
        args.epochs = epochs
        cfg.update(S=S, B=B, train=train, eval=held, epochs=epochs)
        if cfg.get("blocked") is not None:
            cfg["blocked"].cfg["train_set"] = set(train)
        print(f"[steps] T={known.total_steps} steps, S={S} per epoch, epochs={epochs}", flush=True)
        if cfg.get("blocked") is not None:
            _stage_initial(held, train)
        return train, held
    tr.rebuild_subject_split = rebuild_subject_split

    def _stage_initial(held, train):
        ds: BlockedDataset = cfg["blocked"]
        args = cfg["args"]
        root = Path(known.stage_root)
        # same subjects that v1 will choose for the online eval (same function, same seed)
        online = tr._select_online_eval_subjects(eval_subjects=held,
                                                 max_subjects_eval_train=args.max_subjects_eval_train,
                                                 seed=args.seed)
        extra_ids = sorted({s_ for ids in (split or {}).get("online_eval_extra", {}).values() for s_ in ids})
        bad = sorted(set(extra_ids) - set(held))
        if bad:
            raise SystemExit(f"online_eval_extra: {bad[:3]} are not held out")
        eval_names = [n for n in ds.files if _split_name(n)[0] in set(online) | set(extra_ids)]
        K = int(cfg["spec"].get("n_blocks", 1))
        if K > cfg["epochs"]:
            raise SystemExit(f"n_blocks={K} > epochs={cfg['epochs']}: some block would never be trained")
        cfg["blocks"] = partition_blocks(train, cfg["spec"])
        pinned_dom = set(cfg["spec"].get("pin_domains") or [])
        pinned = [s for s in cfg["blocks"][0] if domain_of_name(s + "_GTready_x.npz") in pinned_dom]
        print(f"[steps] {K} blocchi da {[len(b) for b in cfg['blocks']]} soggetti "
              f"({len(pinned)} resident in all: {sorted(pinned_dom) or '-'}), "
              f"epochs {cfg['epochs']} split proportionally; online eval {len(online)} subjects", flush=True)
        _report_expression_fraction(ds, train)
        ds.stage(eval_names, root / "eval")
        ds._parts.append(ds.load(root / "eval", eval_names))
        shutil.rmtree(root / "eval", ignore_errors=True)
        shutil.rmtree(root / "eval_geom", ignore_errors=True)
        _switch_block(0)

    def _report_expression_fraction(ds: BlockedDataset, train: list[str]) -> None:
        """Fraction of expression meshes that the v1 sampler chooses for a subject that has them."""
        by_sid: dict[str, list[int]] = {}
        for i, n in enumerate(ds.files):
            by_sid.setdefault(_split_name(n)[0], []).append(i)
        # one subject per (domain, number of expressions): GNM has 1 or 2, new ICT 8
        picks = {}
        for s_ in train:
            n_ex = sum("rexpr" in ds.files[i] for i in by_sid.get(s_, []))
            if n_ex:
                picks.setdefault((domain_of_name(s_ + "_GTready_x.npz"), n_ex), s_)
        for (dom, n_ex), sid in sorted(picks.items()):
            _expr_fraction_one(ds, by_sid, sid, f"{dom}, {n_ex} expressions")

    def _expr_fraction_one(ds, by_sid, sid, tag):
        topo: dict[str, list[int]] = {}
        for i in by_sid[sid]:
            topo.setdefault(tr.infer_topology_label_from_name(ds.files[i], sid), []).append(i)
        rng = np.random.default_rng(0)
        n_expr = n_tot = 0
        for _ in range(4000):
            for idx, _lab in tr._sample_subject_mesh_entries(sid, {sid: topo},
                                                            int(cfg["args"].max_meshes_per_subject_train), rng):
                n_tot += 1
                n_expr += "rexpr" in ds.files[idx]
        frac = n_expr / max(n_tot, 1)
        cfg["expr_fraction"] = frac
        print(f"[steps] {sid} ({tag}): labels {sorted(topo)} -> expression meshes chosen {frac:.3f} "
              f"(simulation of the v1 sampler, 4000 draws)", flush=True)

    def _names_of(k: int) -> list[str]:
        subj = set(cfg["blocks"][k])
        return [n for n in cfg["blocked"].files if _split_name(n)[0] in subj]

    def _switch_block(k: int):
        ds: BlockedDataset = cfg["blocked"]
        root = Path(known.stage_root)
        dest = root / f"block{k:03d}"
        if cfg.get("pending") and cfg["pending"][0] == k:
            ds.finish(cfg["pending"][1], dest)
        else:
            ds.stage(_names_of(k), dest)
        if len(ds._parts) > 1:
            # frees the previous block BEFORE loading the new one, explicitly: the tuple leaves the
            # list, then gc and malloc_trim, which returns to the system the memory left in the glibc
            # arenas (run <job>: OOM at the first change, see experiments/data_scale/PLAN.md)
            mem_log(f"change {ds.resident_block}->{k}: before freeing")
            old = ds._parts.pop()
            del old
            gc.collect()
            malloc_trim()
            mem_log(f"change {ds.resident_block}->{k}: block {ds.resident_block} freed (gc + malloc_trim)")
            shutil.rmtree(root / f"block{ds.resident_block:03d}", ignore_errors=True)
        # the geometry extracted from the tars is already deleted by prepass_ops; here for safety, because
        # left on /tmp it would accumulate (~3 GB per block, ~130 GB over 40 blocks)
        shutil.rmtree(root / f"block{k:03d}_geom", ignore_errors=True)
        t0 = time.time()
        ds._parts.append(ds.load(dest, _names_of(k)))
        # all the samples of the block are now decoded in RAM: the copy on /tmp (which counts
        # against --mem) is no longer needed. Without this the peak is cache + operators on disk
        # (OOM at 120G on the 400 BFM subjects, jobs <job>/<job>)
        mem_log(f"block {k} loaded, operators still on /tmp")
        shutil.rmtree(dest, ignore_errors=True)
        mem_log(f"block {k} loaded, /tmp freed")
        ds.resident_block = k
        print(f"[steps] block {k} resident ({len(cfg['blocks'][k])} subjects) in {time.time() - t0:.0f}s",
              flush=True)
        nxt = k + 1
        if nxt < len(cfg["blocks"]):
            cfg["pending"] = (nxt, ds.stage(_names_of(nxt), root / f"block{nxt:03d}", wait=False))

    def _train_epoch(*a, **kw):
        epoch = int(kw["epoch"])
        S, B = cfg["S"], cfg["B"]
        remaining = int(known.total_steps) - STATE["steps"]
        steps = min(S, remaining)
        if cfg.get("blocked") is not None:
            k = (epoch - 1) * len(cfg["blocks"]) // cfg["epochs"]   # each block receives its share
            if k != cfg["blocked"].resident_block:
                _switch_block(k)
            pool = cfg["blocks"][k]
        else:
            pool = list(kw["train_subjects"])
        if len(cfg["blocks"] if cfg.get("blocked") is not None else [0]) == 1 and steps == S \
                and S == natural_steps(list(kw["train_subjects"]), B, known.domain_blocked):
            subset = kw["train_subjects"]          # identical v1 epoch: same list
        else:
            subset = epoch_subset(pool, steps, B, int(cfg["args"].seed) + 31 + epoch,
                                  known.domain_blocked, (cfg.get("spec") or {}).get("domain_step_share"))
        kw["train_subjects"] = subset
        before = STATE["steps"]
        pend = cfg.get("pending")
        busy0 = bool(pend and pend[1] is not None and pend[1].poll() is None)
        t0 = time.time()
        stats = orig_epoch(*a, **kw)
        dt = time.time() - t0
        busy1 = bool(pend and pend[1] is not None and pend[1].poll() is None)
        print(f"\n[steps] epoch {epoch}: {STATE['steps'] - before} steps in {dt:.0f}s "
              f"({dt / max(STATE['steps'] - before, 1):.2f} s/step), pre-pass running "
              f"at start={'yes' if busy0 else 'no'} at end={'yes' if busy1 else 'no'}", flush=True)
        if cfg.get("blocked") is not None:
            mem_log(f"end of epoch {epoch}")
        if STATE["steps"] - before != steps:
            # v1 skips the batches without valid pairs: it is reported, and the next epoch catches up
            print(f"[steps] WARNING epoch {epoch}: {STATE['steps'] - before} steps executed, expected {steps}",
                  flush=True)
        return stats
    tr._train_epoch = _train_epoch

    # counts the REAL steps: every optimizer.step() of the optimizer that run_training builds
    lr_steps = sorted((int(b), float(v)) for b, v in
                      (x.split(":") for x in known.lr_steps.split(",") if x)) if known.lr_steps else []

    class CountingAdam(tr.optim.Adam):
        def step(self, *a, **kw):
            n = STATE["steps"] + 1                     # (1-based) number of the step about to be taken
            for boundary, lr in lr_steps:
                if n > boundary and self.param_groups[0]["lr"] != lr:
                    for g in self.param_groups:
                        g["lr"] = lr
                    print(f"\n[steps] step {n}: lr -> {lr:g} (beyond step {boundary})", flush=True)
            STATE["steps"] = n
            return super().step(*a, **kw)
    tr.optim = _Fwd(tr.optim, Adam=CountingAdam)

    # run dir, to write extra_eval.csv into it
    orig_make_run_dir = tr.make_run_dir

    def make_run_dir(*a, **kw):
        cfg["run_dir"] = orig_make_run_dir(*a, **kw)
        return cfg["run_dir"]
    tr.make_run_dir = make_run_dir

    extra = (split or {}).get("online_eval_extra") or {}
    if extra:
        import dataclasses
        orig_eval = tr.evaluate_subject_robustness_grid

        def evaluate(*a, **kw):
            """Usual online eval (chooses the best_by_*), then the same function on each
            ``online_eval_extra`` set (e.g. 16 validation GNM): only recorded, it chooses nothing."""
            res = orig_eval(*a, **kw)
            main_ctx = kw["eval_ctx"]
            args = cfg["args"]
            for dom, ids in extra.items():
                key = f"extra_ctx_{dom}"
                if key not in cfg:
                    plan = tr.build_eval_plan(subj_map=main_ctx.subj_map, eval_subjects=ids,
                                              max_meshes_per_subject_eval=int(args.max_meshes_per_subject_eval),
                                              seed=int(args.seed) + 91_000)
                    cache = tr.preload_eval_samples(dataset=main_ctx.dataset, eval_plan=plan, workers=2)
                    cfg[key] = dataclasses.replace(main_ctx, eval_subjects=list(ids), eval_plan=plan,
                                                   sample_cache=cache)
                r = orig_eval(*a, **{**kw, "eval_ctx": cfg[key]})
                vals = {k: float(r[k]) for k in ("spearman_clean", "pearson_clean", "auc_r")}
                print(f"[steps] extra eval {dom} ({len(ids)} subjects, step {STATE['steps']}): "
                      + " ".join(f"{k}={v:.4f}" for k, v in vals.items()), flush=True)
                csv = Path(cfg["run_dir"]) / "extra_eval.csv"
                new_file = not csv.exists()
                with open(csv, "a") as fh:
                    if new_file:
                        fh.write("step,domain,n_subjects,spearman_clean,pearson_clean,auc_r\n")
                    fh.write(f"{STATE['steps']},{dom},{len(ids)},{vals['spearman_clean']:.6f},"
                             f"{vals['pearson_clean']:.6f},{vals['auc_r']:.6f}\n")
            return res
        tr.evaluate_subject_robustness_grid = evaluate

    if lr_steps:
        class FixedSchedule:
            """In place of ReduceLROnPlateau: the lr is decided by CountingAdam by step number."""

            def __init__(self, *a, **kw):
                pass

            def step(self, *a, **kw):
                pass
        tr.ReduceLROnPlateau = FixedSchedule
        print(f"[steps] lr at fixed steps {lr_steps} (ReduceLROnPlateau disabled)", flush=True)

    if known.plateau_patience is not None:
        # the recipe uses ReduceLROnPlateau(patience=8) per EPOCH: with shorter epochs it is
        # brought back to the same STEPS (e.g. 8 epochs of 880 = 64 epochs of 110)
        orig_plateau = tr.ReduceLROnPlateau

        def plateau(opt, **kw):
            kw["patience"] = int(known.plateau_patience)
            print(f"[steps] ReduceLROnPlateau patience={kw['patience']} epochs", flush=True)
            return orig_plateau(opt, **kw)
        tr.ReduceLROnPlateau = plateau

    if known.data_spec:
        if not known.split_json:
            raise SystemExit("--data-spec requires --split-json")
        spec = json.loads(Path(known.data_spec).read_text())
        cfg["spec"] = spec
        sources = collect_sources(spec)
        if spec.get("label_groups"):
            install_label_groups(spec["label_groups"])
        aug = spec.get("aug") or None
        if aug and not (float(aug.get("rot_deg", 0)) > 0 or float(aug.get("reflect_p", 0)) > 0):
            aug = None
        cfg["blocked"] = BlockedDataset(sources, {
            "labels": spec.get("labels"), "convention": spec.get("convention", "areanorm"),
            "prepass_proc": int(known.prepass_proc), "cache_workers": int(known.cache_workers),
            "cache_residency": known.cache_residency, "cache_max_gb": float(known.cache_max_gb),
            "device": None, "canon": spec.get("canon") or None, "aug": aug, "train_set": set(),
            "tar_index": spec.get("tar_index"), "view_bytes_json": spec.get("view_bytes_json"),
            "aug_rng": np.random.default_rng(int(spec.get("aug_seed", 0)))})
        print(f"[steps] frame: canon={spec.get('canon') or 'off'} aug={aug or 'off'}", flush=True)
        if not known.pin_cache:
            # pinned memory: it does not appear in MaxRSS but the cgroup counts it, and the CachingHostAllocator
            # rounds it to the power of 2 (S3: cgroup 117.8 GiB against 61 of MaxRSS). Off in the
            # block cache; the copy towards the GPU becomes pageable (cost measured in the smoke test).
            import fast_data as fd
            orig_res = fd._to_residency
            fd._to_residency = lambda sample, device, pin: orig_res(sample, device, False)
            print("[steps] block cache NOT pinned", flush=True)
        factory = lambda *_a, **_k: cfg["blocked"]  # noqa: E731
        du.GTReadyDataset = factory
        tr.GTReadyDataset = factory
        print(f"[steps] data-spec {known.data_spec}: {len(sources)} mesh, staging in {known.stage_root}",
              flush=True)


def check_gt_scale(rest: list[str], keep_scale: bool) -> None:
    """Fails if the GT has maximum > 1 (GT extended at the ICT-5000 scale) and --gt-keep-scale is missing:
    ``load_gt_distance_matrix`` would divide EVERYTHING, BFM included, by that maximum."""
    if "--dist_npz" not in rest:
        return
    side = Path(rest[rest.index("--dist_npz") + 1]).with_suffix(".json")
    if not side.exists():
        return
    man = json.loads(side.read_text())
    gmax = float(man.get("global_max", 1.0))
    if gmax > 1.0 + 1e-6 and not keep_scale:
        raise SystemExit(f"GT {side.with_suffix('.npz').name}: maximum {gmax:.4f} > 1 (scale {man.get('scale')}); "
                         "--gt-keep-scale is required, otherwise every distance would be divided by the maximum")
    if keep_scale:
        print(f"[steps] GT {side.with_suffix('.npz').name}: maximum {gmax:.4f}, read at unchanged scale", flush=True)


def main() -> None:
    # allow_abbrev=False: with abbreviations the recipe flag `--lr 1e-4` was taken as
    # `--lr-steps 1e-4` and removed from the v1 trainer (smoke <job>)
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--total-steps", type=int, default=0)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--split-json", default="")
    p.add_argument("--frozen-heldout", default="")
    p.add_argument("--data-spec", default="")
    p.add_argument("--stage-root", default="")
    p.add_argument("--prepass-proc", type=int, default=16)
    p.add_argument("--domain-blocked", action="store_true")
    p.add_argument("--eval_domain", default="")
    p.add_argument("--gt-keep-scale", action="store_true")
    p.add_argument("--plateau-patience", type=int, default=None)
    p.add_argument("--lr-steps", default="",
                   help="schedule at fixed steps 'step:lr,...': lr from the following step (e.g. 81747:5e-5 "
                        "= the halving of the joint model <job>); disables ReduceLROnPlateau")
    p.add_argument("--pin-cache", action="store_true",
                   help="keeps pinned memory in the block cache (default: off, see install)")
    p.add_argument("--train-threads", type=int, default=0,
                   help="torch threads of the training process (0 = default): it must be limited because "
                        "the pre-pass of the next block runs in parallel on the same cores")
    known, rest = p.parse_known_args()

    if known.total_steps <= 0:
        if known.data_spec or known.split_json or known.domain_blocked:
            raise SystemExit("--data-spec/--split-json/--domain-blocked require --total-steps")
        sys.argv = [sys.argv[0]] + rest
        train_fast.main()                         # usual behaviour
        return

    # train_fast flags that are needed here too; they stay in `rest` for train_fast
    q = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    q.add_argument("--cache-residency", default="ram")
    q.add_argument("--cache-workers", type=int, default=16)
    q.add_argument("--cache-max-gb", type=float, default=900.0)
    q.add_argument("--no-cache", action="store_true")
    fast, _ = q.parse_known_args(rest)
    for k, v in vars(fast).items():
        setattr(known, k, v)
    if known.data_spec:
        if not known.stage_root:
            raise SystemExit("--data-spec requires --stage-root")
        if "--no-cache" not in rest:
            rest = rest + ["--no-cache"]          # the cache is built by the blocks

    if known.lr_steps and known.plateau_patience is not None:
        raise SystemExit("--lr-steps and --plateau-patience are alternatives")
    if known.train_threads > 0:
        import torch
        torch.set_num_threads(int(known.train_threads))
        print(f"[steps] torch threads of the training: {torch.get_num_threads()}", flush=True)
    check_gt_scale(rest, known.gt_keep_scale)

    import robustness.train_runner  # noqa: F401
    install(known)
    if known.gt_keep_scale:
        install_gt_keep_scale()        # before train_v2: its NaN guard wraps this one
    sys.argv = [sys.argv[0]] + rest
    if known.domain_blocked:
        import train_v2
        batch = int(rest[rest.index("--batch_subjects") + 1])
        with train_v2._patched_v1(batch, str(known.eval_domain)):
            train_fast.main()
    else:
        train_fast.main()
    print(f"[steps] steps executed: {STATE['steps']} (richiesti {known.total_steps})", flush=True)


if __name__ == "__main__":
    main()

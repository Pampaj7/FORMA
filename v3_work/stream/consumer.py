"""Consumer of the P1 pipeline: batches of the v3 trainer from the shards of the ring, batch GT on the fly.

One ``StreamConsumer`` per DDP rank. It reads the shards via mmap (``ring.ShardReader``): they are files on tmpfs, so
the 8 ranks of a node share ONE copy (the page cache), and nobody copies the whole shard, only the views
it uses. The ranks split the shards (``seq % world == rank``): each identity ends up at a single rank.

Reuse: each group (an identity with its views) is drawn up to ``reuse`` times, a SOFT cap: if the
eligible ones are not enough for a batch the least used groups beyond the cap are taken (``over_reuse_groups``,
counted), so the GPU never waits for the producers, except at startup (``min_groups``). With ``reuse_hard`` the cap is
HARD: the batch waits for ``B`` identities below the cap (waiting in ``wait_s``), never beyond. At each use the views
receive a rotation (yaw, pitch, roll uniform within ``rot_deg``; a single value = all three, 0 = none,
like C3M) and a scale (1 +- ``scale``) anew, without recomputing the operators, which are intrinsic. The measured
reuse factor is uses / distinct views used: cumulative (``reuse_factor``) and per epoch (``reuse_epoch`` in the
StreamPlans row, the steady-state reuse).

Each served view is the loader sample (centre and maxabs, normalized eigenvalues, scaled gradients: the
producer has already computed them, views.serve_like_loader), in the same types and layout (eigenvectors in column
order, sparse COO int64), then the trainer's ``input_norm`` and the augmentation. The samples of the next batch are
prepared in threads while the GPU works on the current one (``prefetch``).

GT: ``StreamGT`` has the interface of the trainer's GT matrix (``gt[np.ix_(rows, columns)]`` and
``name_to_idx``), with g_ij = ||s_i - s_j|| / sqrt(A) / ``gt_mm``: the unified GT of datasets/UNIFIED_GT
(train_gt.py), in its scale (mm per unit = its maximum, 14.16 mm) if ``gt_mm`` is not given.
With ``gt_kind`` fr or sr (shards of ``producer.py --canonical-gt``) the vector is that of the E12 GT
(targets.py: FR in mm, SR dimensionless), same formula; ``StreamGT.log_s`` keeps log S_i (factorized head).

Global input (``input_norm`` global): X = ((V - c) f) / L0 as global_v3 (centre with the ``area_weights`` weights,
f = sqrt(area_mm2 / area(V)) with ``area_mm2`` from the view metadata), without R_d: the views are already in the canonical
frame. Then the rotation; the augmentation scale must be 0 (it would change the size without the target).

On several nodes each node has its own ring: the shards are split among the ranks OF THE NODE (``shard_rank``,
``shard_world`` = local rank and number of local ranks), not among all.

Extra rings (``extra_rings``: [(directory, rank, world)]): for example a SHARED ring on shared storage, written by
CPU-only producers on other nodes and read by all ranks of all nodes (split by the global rank). Their shards
enter the same pool with a negative sequence number, -(i * EXTRA_OFFSET + seq), and the directory is re-read
at most every ``extra_refresh_s`` seconds (scandir on shared storage). The seq_* statistics stay those of the local ring.
With ``extra_mirror`` (a local directory, on /tmp) a thread copies the rank's shards into RAM (newest
first) and the consumer reads the copies: read directly from shared storage, the first access to each group (client
readahead) cost ~2 s per step in the main thread (measured on 9 October, trial_2gpu).

Sources (``domains``): only the groups with ALL sources among those (template, second identity of the hybrids, source
of the transferred expression) enter the pool (e.g. the open core from a ring with everything).

Single-domain batches (``StreamPlans(batch_domains=[...])``, the default of train_stream.py): the semantics of
``sampler_v3.plan_epoch_balanced`` with ``mixed=False`` and alpha 0, i.e. C3F/C3M (``--sampler balanced --domain-alpha 0
--batch-domains single``): the steps of the rank's epoch are split in equal parts among the domains (largest remainder),
in permuted order, and each batch takes its identities from a single domain (that of the group, ``hg["domain"]``).
Without it (``batch_domains=None``) the batches mix the domains, as before. ``log_batches``: domain and sources of each
identity of the first N plans of the rank in ``batch_log`` (control csv); the counters cover the whole run:
``batches_mixed`` and ``batches_by_domain`` per template, ``batches_mixed_sources`` and ``batches_by_sources`` per
SOURCES (``prov.sources`` of the groups: template, second identity of the hybrids, source of the transferred expression):
a batch is mixed by sources if it contains material from more than one 3DMM (or FaMoS).
Log of the used views (``log_views``): at the FIRST draw of each view a row with domain, origin,
license, group seed, index in the recipe, discretization, expression, frame, noise seed,
vertices, area, S_i; ``flush_log`` writes a compressed npz with compact columns (~64 bytes per view before
compression). With StreamPlans the rows of a plan are kept aside until the plan is passed to the trainer (the
next one, already drawn, is not trained if the epoch stops earlier); train_stream.py writes them at every resume
checkpoint.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (THIS_DIR, REPO_ROOT / "v3_work" / "trainer"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ring import Ring, ShardReader  # noqa: E402

EXTRA_OFFSET = 10 ** 12


class StreamGT:
    """Unified GT from the vectors s_i of the identities of the batch, with the interface of the trainer's matrix."""

    def __init__(self, area_total: float, gt_mm: float, keep: int = 8192) -> None:
        self.norm = float(np.sqrt(area_total)) * float(gt_mm)
        self.keep = int(keep)
        self.name_to_idx: dict = {}
        self.domain: dict = {}
        self.log_s: dict = {}                    # key -> log S_i (mm), if the producer computed it
        self._key_of: dict = {}                  # row -> key
        self._s: OrderedDict = OrderedDict()     # row -> s_i float64, in order of use (the oldest are pruned)
        self._next = 0
        self.shape = (np.inf, np.inf)

    def register(self, key: str, s: np.ndarray, domain: str, log_s: float | None = None) -> int:
        row = self.name_to_idx.get(key)
        if row is None:
            row = self._next
            self._next += 1
            self.name_to_idx[key] = row
            self._key_of[row] = key
            self.domain[key] = domain
            self._s[row] = np.asarray(s, dtype=np.float64).copy()
            if log_s is not None:
                self.log_s[key] = float(log_s)
        self._s.move_to_end(row)
        while len(self._s) > self.keep:
            old, _ = self._s.popitem(last=False)
            k = self._key_of.pop(old)
            del self.name_to_idx[k]
            self.domain.pop(k, None)
            self.log_s.pop(k, None)
        return row

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError("StreamGT can only be read as gt[np.ix_(rows, columns)]")
        r, c = (np.asarray(k).reshape(-1) for k in key)
        u, inv = np.unique(np.concatenate([r, c]), return_inverse=True)
        S = np.stack([self._s[int(i)] for i in u])
        D = np.sqrt(((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)) / self.norm     # diagonal exactly 0
        return D[np.ix_(inv[:len(r)], inv[len(r):])]


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Ry(yaw) Rx(pitch) Rz(roll), degrees, in the canonical frame (+y up, +z out of the face)."""
    a, b, c = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


class StreamConsumer:
    def __init__(self, root: str | Path, rank: int = 0, world: int = 1, reuse: float = 4.0, seed: int = 0,
                 input_norm: str = "maxabs", area_weights: str = "mass", rot_deg=(30.0, 15.0, 10.0),
                 scale: float = 0.1, min_groups: int = 0, wait_s: float = 900.0, prefetch: int = 4,
                 gt: StreamGT | None = None, gt_kind: str = "unified", global_unit_mm: float = 100.0,
                 global_ops: str = "areanorm", shard_rank: int | None = None, shard_world: int | None = None,
                 extra_rings=(), extra_refresh_s: float = 10.0, domains=None, log_views: bool = False,
                 extra_mirror: str | Path = "", mirror_threads: int = 1, batch_log: str | Path = "",
                 log_batches: int = 0, reuse_hard: bool = False) -> None:
        self.ring = Ring(root)
        self.extra = [(Ring(r), int(er), int(ew)) for r, er, ew in extra_rings]
        self.extra_refresh_s = float(extra_refresh_s)
        self._extra_present: dict = {}
        self._extra_t = -1e18
        self.domains = set(domains) if domains else None
        self.log_views = bool(log_views)
        self._log_rows: list = []
        self.batch_log, self.log_batches = (Path(batch_log) if batch_log else None), int(log_batches)
        self.rank, self.world = int(rank), int(world)
        self.mirror = None
        if extra_mirror and self.extra:
            self.mirror = [Ring(Path(extra_mirror) / f"rank{self.rank:03d}_x{i}") for i in range(1, len(self.extra) + 1)]
            self.mstat = {"copied": 0, "bytes": 0, "seconds": 0.0, "missed": 0, "removed": 0}
            self.mirror_threads = max(1, int(mirror_threads))
            threading.Thread(target=self._mirror_loop, daemon=True).start()
        self.shard_rank = self.rank if shard_rank is None else int(shard_rank)
        self.shard_world = self.world if shard_world is None else int(shard_world)
        if gt_kind not in ("unified", "fr", "sr"):
            raise ValueError(f"gt_kind {gt_kind!r} (unified|fr|sr)")
        self.gt_kind = gt_kind
        self.global_unit_mm, self.global_ops = float(global_unit_mm), global_ops
        if input_norm == "global" and scale > 0:
            raise ValueError("global input: the augmentation scale must be 0 (it changes the size, not the "
                             "target; the scale with target is the trainer's --scale-aug)")
        self.reuse = float(reuse)
        self.reuse_hard = bool(reuse_hard)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7_001, self.rank]))
        self.input_norm, self.area_weights = input_norm, area_weights
        self.rot_deg, self.scale = tuple(float(x) for x in rot_deg), float(scale)
        if len(self.rot_deg) == 1:
            self.rot_deg *= 3
        if len(self.rot_deg) != 3:
            raise ValueError(f"rot_deg {rot_deg}: yaw,pitch,roll or a single value")
        self.min_groups, self.wait_s = int(min_groups), float(wait_s)
        self.gt = gt
        import data_v3  # noqa: F401  (imported here, not for the first time in a materialize thread)
        self.readers: dict = {}            # seq -> ShardReader
        self.pool: dict = {}               # (seq, g) -> state of the group
        self.pending: dict = {}            # seq -> views reserved and not yet served
        self.handles: dict = {}            # handle -> (seq, Future)
        self.plan_handles: list = []       # handles per plan, to drop those never served
        self._next_handle = 0
        self.pool_ex = ThreadPoolExecutor(max_workers=max(1, int(prefetch))) if prefetch > 0 else None
        self.c = {"plans": 0, "uses": 0, "unique_views_used": 0, "views_seen": 0, "groups_seen": 0,
                  "groups_evicted_unused": 0, "views_evicted_unused": 0, "over_reuse_groups": 0, "wait_s": 0.0,
                  "serve_s": 0.0, "plan_s": 0.0, "age_sum_s": 0.0, "age_max_s": 0.0, "by_domain": {}, "by_label": {},
                  "seq_used_min": None, "seq_used_max": None, "seq_mod_seen": set(), "uses_by_ring": {},
                  "batches_mixed": 0, "batches_by_domain": {}, "batches_mixed_sources": 0, "batches_by_sources": {}}

    # --- ring -----------------------------------------------------------------------------------------
    def refresh(self) -> None:
        present = {seq: p for seq, p in self.ring.seqs().items() if seq % self.shard_world == self.shard_rank}
        if self.extra:
            if time.time() - self._extra_t >= self.extra_refresh_s:
                src = [(m, er, ew) for m, (_, er, ew) in zip(self.mirror, self.extra)] if self.mirror else self.extra
                self._extra_present = {-(i * EXTRA_OFFSET + seq): p for i, (rg, er, ew) in enumerate(src, 1)
                                       for seq, p in rg.seqs().items() if seq % ew == er}
                self._extra_t = time.time()
            present.update(self._extra_present)
        for seq, p in present.items():
            if seq in self.readers:
                continue
            try:
                rd = ShardReader(p)
            except (FileNotFoundError, ValueError):     # deleted between listing and opening
                continue
            self.readers[seq] = rd
            for g, hg in enumerate(rd.groups):
                # all the sources of the group (a hybrid or a transfer has more than one), not only the template
                if self.domains is not None and not set((hg.get("prov") or {}).get("sources") or [hg["domain"]]) \
                        <= self.domains:
                    continue
                self.pool[(seq, g)] = {"key": hg["key"], "domain": hg["domain"], "uses": 0,
                                       "view_uses": np.zeros(len(hg["views"]), dtype=np.int64),
                                       "t_created": rd.head["t_created"]}
                self.c["views_seen"] += len(hg["views"])
                self.c["groups_seen"] += 1
        for seq in [s for s in self.readers if s not in present]:      # left the ring
            for g in range(len(self.readers[seq].groups)):
                st = self.pool.pop((seq, g), None)
                if st is not None:
                    self.c["views_evicted_unused"] += int((st["view_uses"] == 0).sum())
                    self.c["groups_evicted_unused"] += int(st["uses"] == 0)
            if not self.pending.get(seq):
                del self.readers[seq]
                self.pending.pop(seq, None)

    def _mirror_loop(self) -> None:
        """Local copy of the rank's shards in the extra rings (newest first, at most 16 per round,
        then the ring is re-read); removes the copies of the shards that left the shared ring (whoever has them mapped
        keeps reading them)."""
        while True:
            busy = False
            for (rg, er, ew), dst in zip(self.extra, self.mirror):
                try:
                    want = {seq: p for seq, p in rg.seqs().items() if seq % ew == er}
                except OSError:
                    continue
                have = dst.seqs()
                todo = sorted(set(want) - set(have), reverse=True)
                n = 16 * self.mirror_threads
                busy |= len(todo) > n

                def copy(seq, dst=dst, want=want) -> None:
                    t0 = time.time()
                    tmp = dst.tmp / f"{seq:010d}.{os.getpid()}.{threading.get_ident()}"
                    out = dst.shards / f"{seq:010d}.shard"
                    try:
                        shutil.copyfile(want[seq], tmp)
                        os.replace(tmp, out)
                    except OSError:                    # left the shared ring before the copy
                        self.mstat["missed"] += 1
                        tmp.unlink(missing_ok=True)
                        return
                    self.mstat["copied"] += 1
                    self.mstat["bytes"] += out.stat().st_size
                    self.mstat["seconds"] += time.time() - t0

                if self.mirror_threads == 1:
                    for seq in todo[:n]:
                        copy(seq)
                else:                                  # shared storage scales with parallel streams (bench_ceph.py)
                    with ThreadPoolExecutor(self.mirror_threads) as ex:
                        list(ex.map(copy, todo[:n]))
                for seq in set(have) - set(want):
                    try:
                        have[seq].unlink(missing_ok=True)
                    except OSError:
                        continue
                    self.mstat["removed"] += 1
            if not busy:
                time.sleep(self.extra_refresh_s)

    def _wait_for(self, n: int, domain: str | None = None, eligible: bool = False) -> None:
        """Waits for ``n`` distinct identities in the rank's pool (of ``domain`` only, if given; with ``eligible`` only
        those below the reuse cap)."""
        t0 = time.time()
        while len({st["key"] for st in self.pool.values() if (domain is None or st["domain"] == domain)
                   and not (eligible and st["uses"] >= self.reuse)}) < n:
            if time.time() - t0 > self.wait_s:
                raise TimeoutError(f"ring {self.ring.root}: fewer than {n} identities{' ' + domain if domain else ''} "
                                   f"for rank {self.rank} after {self.wait_s:.0f}s (producers stopped?)")
            time.sleep(0.5)
            self.refresh()
        self.c["wait_s"] += time.time() - t0

    # --- batch ------------------------------------------------------------------------------------------
    def pick(self, B: int, max_views: int, rng: np.random.Generator, domain: str | None = None) -> list:
        """B groups with distinct keys (of ``domain`` only, if given): eligible (uses < reuse) in random order,
        then the least used. Returns [(seq, g, [views])]; updates the use counters."""
        self.refresh()
        self._wait_for(max(B, self.min_groups))
        if domain is not None:
            self._wait_for(B, domain)
        if self.reuse_hard:
            self._wait_for(B, domain, eligible=True)
        keys =[k for k, st in self.pool.items() if domain is None or st["domain"] == domain]
        out, seen = [], set()

        def take(k) -> bool:
            st = self.pool[k]
            if st["key"] in seen:
                return False
            seen.add(st["key"])
            nv = len(st["view_uses"])
            vs = list(range(nv)) if nv <= max_views else sorted(rng.choice(nv, size=max_views, replace=False).tolist())
            out.append((k[0], k[1], vs))
            return len(out) == B

        # eligible in random order, stopping at the B-th (the per-rank pool has thousands of groups)
        done = False
        for i in rng.permutation(len(keys)):
            k = keys[int(i)]
            if self.pool[k]["uses"] < self.reuse and take(k):
                done = True
                break
        if not done and self.reuse_hard:
            raise RuntimeError(f"hard reuse cap {self.reuse:g}: fewer than {B} eligible identities after waiting")
        if not done:          # not enough: the least used beyond the cap
            for k in sorted((k for k in keys if self.pool[k]["uses"] >= self.reuse), key=lambda k: self.pool[k]["uses"]):
                if self.pool[k]["key"] not in seen:
                    self.c["over_reuse_groups"] += 1
                if take(k):
                    break
        now = time.time()
        for seq, g, vs in out:
            st = self.pool[(seq, g)]
            st["uses"] += 1
            for v in vs:
                if st["view_uses"][v] == 0:
                    self.c["unique_views_used"] += 1
                    if self.log_views:
                        self._log(seq, g, v, now)
                st["view_uses"][v] += 1
            self.c["uses"] += len(vs)
            age = now - st["t_created"]
            self.c["age_sum_s"] += age * len(vs)
            self.c["age_max_s"] = max(self.c["age_max_s"], age)
            self.c["by_domain"][st["domain"]] = self.c["by_domain"].get(st["domain"], 0) + len(vs)
            ri = str(-seq // EXTRA_OFFSET) if seq < 0 else "0"
            self.c["uses_by_ring"][ri] = self.c["uses_by_ring"].get(ri, 0) + len(vs)
            if seq < 0:
                continue
            self.c["seq_used_min"] = seq if self.c["seq_used_min"] is None else min(self.c["seq_used_min"], seq)
            self.c["seq_used_max"] = seq if self.c["seq_used_max"] is None else max(self.c["seq_used_max"], seq)
            self.c["seq_mod_seen"].add(seq % self.shard_world)
        return out

    # --- log of the used views ------------------------------------------------------------------------
    # log columns: categorical (codes + ``<name>_vocab``) and numeric with their types; ~64 bytes per view
    LOG_CAT = ("domain", "origin", "license", "label", "expr", "person")
    LOG_NUM = {"license_rank": np.int8, "seed0": np.int64, "seed1": np.int32, "seed2": np.int32, "vi": np.int8,
               "frame": np.int32, "noise_seed": np.int64, "n": np.int32, "area_mm2": np.float32, "S": np.float32,
               "ring": np.int8, "seq": np.int64, "t_first_use": np.float64}

    def _log(self, seq: int, g: int, v: int, now: float) -> None:
        rd = self.readers[seq]
        hg = rd.groups[g]
        m = hg["views"][v]
        pr = hg.get("prov") or {}
        sd = (list(pr.get("seed") or []) + [-1, -1, -1])[:3]
        self._log_rows.append({
            "key": "" if pr.get("seed") else hg["key"], "domain": hg["domain"], "origin": hg.get("origin", ""),
            "license": pr.get("license", ""), "person": pr.get("person") or "", "label": m["label"], "expr": m["expr"],
            "license_rank": pr.get("license_rank", -1), "seed0": sd[0], "seed1": sd[1], "seed2": sd[2],
            "vi": m.get("vi", v), "frame": m.get("frame", -1), "noise_seed": m.get("noise_seed", -1), "n": m["n"],
            "area_mm2": m.get("area_mm2", np.nan), "S": hg.get("S", np.nan),
            "ring": (-seq // EXTRA_OFFSET) if seq < 0 else 0, "seq": (-seq) % EXTRA_OFFSET if seq < 0 else seq,
            "t_first_use": now})

    def flush_log(self, path: Path) -> int:
        """Writes the accumulated rows (compressed npz, compact columns) and empties them; returns the number of rows.
        The identity is the seed (seed0, seed1, seed2) of the group, for FaMoS also the person: the coefficients are
        regenerated from the seed (regen.py) and stay in the shards (``zid``), not in the log. ``key`` only for the groups
        without provenance."""
        rows = self._log_rows
        self._log_rows = []
        if not rows:
            return 0
        out = {}
        for k in self.LOG_CAT + ("key",):
            vocab, codes = np.unique(np.asarray([r[k] for r in rows], dtype=str), return_inverse=True)
            if k == "key" and len(vocab) == 1 and vocab[0] == "":
                continue
            out[k] = codes.astype(np.uint8 if len(vocab) < 256 else np.uint32)
            out[f"{k}_vocab"] = vocab
        for k, dt in self.LOG_NUM.items():
            out[k] = np.asarray([r[k] for r in rows], dtype=dt)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path)
        return len(rows)

    def plan(self, B: int, max_views: int, drawcfg, rng: np.random.Generator, domain: str | None = None,
             epoch: int = 0):
        """A BatchPlan of the trainer (sampler_v3): subjects = keys of the identities (of ``domain`` only, if given),
        entries with handles to the stream; batch noise as _draw_batch (probability, log-uniform sigma, mode
        per mesh)."""
        from robustness.noise import sample_log_uniform_sigma
        from sampler_v3 import BatchPlan
        t0 = time.perf_counter()
        picked = self.pick(B, max_views, rng, domain)
        doms = [self.readers[seq].groups[g]["domain"] for seq, g, _ in picked]
        if len(set(doms)) > 1:
            self.c["batches_mixed"] += 1
        bd = doms[0] if len(set(doms)) == 1 else "mixed"
        self.c["batches_by_domain"][bd] = self.c["batches_by_domain"].get(bd, 0) + 1
        # sources of each group (a hybrid or an expression transfer has more than one)
        srcs = [sorted((self.readers[seq].groups[g].get("prov") or {}).get("sources") or [d])
                for (seq, g, _), d in zip(picked, doms)]
        allsrc = sorted({x for ss in srcs for x in ss})
        if len(allsrc) > 1:
            self.c["batches_mixed_sources"] += 1
        bs = "+".join(allsrc)
        self.c["batches_by_sources"][bs] = self.c["batches_by_sources"].get(bs, 0) + 1
        if self.batch_log is not None and self.c["plans"] < self.log_batches:
            new = not self.batch_log.exists()
            with open(self.batch_log, "a") as fh:
                if new:
                    fh.write("plan,epoch,rank,domain_drawn,n_ids,n_views,domains,sources,mixed_sources\n")
                fh.write(f"{self.c['plans']},{epoch},{self.rank},{domain or '-'},{len(picked)},"
                         f"{sum(len(vs) for _, _, vs in picked)},{'|'.join(doms)},"
                         f"{'|'.join('+'.join(ss) for ss in srcs)},{int(len(allsrc) > 1)}\n")
        do_noise = bool(rng.uniform() < float(drawcfg.p_noise))
        sigma = sample_log_uniform_sigma(drawcfg.sigma_min, drawcfg.sigma_max, rng) if do_noise else 0.0
        probs = np.asarray(drawcfg.noise_mode_probs, dtype=np.float64)
        plan = BatchPlan(subjects=[], sigma=float(sigma))
        hs = []
        for seq, g, vs in picked:
            rd = self.readers[seq]
            hg = rd.groups[g]
            key = hg["key"]
            if self.gt is not None:
                vec = rd.s(g) if self.gt_kind == "unified" else rd.target(g, self.gt_kind)
                self.gt.register(key, vec, hg["domain"], float(np.log(hg["S"])) if "S" in hg else None)
            plan.subjects.append(key)
            for v in vs:
                meta = hg["views"][v]
                topo = meta["label"] + ("+x" if meta["expr"] == "expr" else "")
                self.c["by_label"][topo] = self.c["by_label"].get(topo, 0) + 1
                h = self._book(seq, g, v)
                hs.append(h)
                mode = ""
                if sigma > 0.0:
                    mode = drawcfg.noise_modes[0] if len(drawcfg.noise_modes) == 1 else \
                        drawcfg.noise_modes[int(rng.choice(len(drawcfg.noise_modes), p=probs))]
                plan.entries.append((key, h, topo, mode))
        self.plan_handles.append(hs)
        while len(self.plan_handles) > 3:          # plans never served (resume mid-epoch): they are freed
            for h in self.plan_handles.pop(0):
                self._drop(h)
        self.c["plans"] += 1
        self.c["plan_s"] += time.perf_counter() - t0
        return plan

    def _book(self, seq: int, g: int, v: int) -> int:
        h = self._next_handle
        self._next_handle += 1
        rot = [float(self.rng.uniform(-a, a)) if a > 0 else 0.0 for a in self.rot_deg]
        sc = float(self.rng.uniform(1.0 - self.scale, 1.0 + self.scale)) if self.scale > 0 else 1.0
        self.pending[seq] = self.pending.get(seq, 0) + 1
        args = (self.readers[seq], g, v, rot, sc)
        fut = self.pool_ex.submit(self.materialize, *args) if self.pool_ex is not None else args
        self.handles[h] = (seq, fut)
        return h

    def _drop(self, h: int) -> None:
        item = self.handles.pop(h, None)
        if item is None:
            return
        seq, fut = item
        if hasattr(fut, "cancel"):
            fut.cancel()
        self.pending[seq] -= 1

    # --- serving ---------------------------------------------------------------------------------------
    def materialize(self, rd: ShardReader, g: int, v: int, rot, sc: float) -> dict:
        """The loader sample of view (g, v), copied out of the map, with input_norm and augmentation."""
        import torch
        import data_v3 as dv
        a = rd.view(g, v)
        meta = rd.groups[g]["views"][v]
        n = int(meta["n"])
        t = {f: torch.from_numpy(np.array(a[f])) for f in a}
        ev = t["evecs"].float()
        s = dv._serve({"verts": t["verts"], "faces": t["faces"], "mass": t["mass"], "evals": t["evals"],
                       "evecs": ev.t() if meta["evecs_f"] else ev,
                       "gradX": dv._CompactSparse.from_parts(t["gxi"], t["gxv"], (n, n)),
                       "gradY": dv._CompactSparse.from_parts(t["gyi"], t["gyv"], (n, n))})
        V = s["verts"]
        if self.input_norm == "global":     # true mm / L0 (global_v3), already in the canonical frame
            import global_v3
            if "area_mm2" not in meta:
                raise KeyError(f"{rd.path}: view without area_mm2 (producer.py --canonical-gt)")
            c, f = global_v3.frame_params(V, s["faces"], s["mass"], s["evecs"], float(meta["area_mm2"]),
                                          self.area_weights)
            V = global_v3.apply(V, c, f, np.eye(3), self.global_unit_mm)
            if self.global_ops == "mm":
                s["mass"], s["evecs"] = global_v3.ops_to_mm(s["mass"], s["evecs"], float(meta["area_mm2"]),
                                                            self.global_unit_mm)
        elif self.input_norm == "sqrt_area":
            if self.area_weights == "mass":
                V = dv.reframe_sqrt_area(V, s["mass"], s["faces"])
            else:
                import area_v3
                w = area_v3.area_weights(self.area_weights, V, s["faces"], s["mass"], s["evecs"])
                V = (V - (w.unsqueeze(1) * V).sum(0, keepdim=True) / w.sum()) / torch.sqrt(w.sum())
        if any(rot) or sc != 1.0:
            R = torch.as_tensor(sc * rotation(*rot).T, dtype=V.dtype)
            V = V @ R
        s["verts"] = V.contiguous()
        s["name"] = f"{rd.groups[g]['key']}#{rd.seq}.{v}"
        return s

    def __getitem__(self, h: int) -> dict:
        t0 = time.perf_counter()
        seq, fut = self.handles.pop(int(h))
        s = fut.result() if hasattr(fut, "result") else self.materialize(*fut)
        self.pending[seq] -= 1
        self.c["serve_s"] += time.perf_counter() - t0
        return s

    def __len__(self) -> int:
        return self._next_handle

    # --- statistics ------------------------------------------------------------------------------------
    def stats(self) -> dict:
        c = dict(self.c)
        c["seq_mod_seen"] = sorted(c["seq_mod_seen"])     # always [shard_rank]: the others' shards are not touched
        c["reuse_factor"] = c["uses"] / max(c["unique_views_used"], 1)
        c["mean_age_s"] = c["age_sum_s"] / max(c["uses"], 1)
        c["pool_groups"] = len(self.pool)
        c["pool_shards"] = len(self.readers)
        c["rank"], c["world"], c["reuse_cap"] = self.rank, self.world, self.reuse
        c["reuse_hard"] = self.reuse_hard
        c["shard_rank"], c["shard_world"] = self.shard_rank, self.shard_world
        if self.mirror:
            c["mirror"] = dict(self.mstat)
        return c


class StreamPlans:
    """The ``steps`` BatchPlans of an epoch, drawn one at a time (the list of the v3 trainer is deterministic,
    the stream is not). The next plan is created while the current one is on the GPU, so its samples are prepared in
    advance; its rows of the view log enter ``consumer._log_rows`` only when it is passed to the trainer.
    At the end of the iteration (even if interrupted) a statistics row in ``log_path`` (``views_logged``: log rows
    of the plans given to the trainer; the log is written by train_stream.py with the checkpoints).
    ``skip`` (mid-epoch resume of a preemptible run, train_stream.preempt_train_epoch): the first ``skip``
    plans are None, without drawing anything from the ring; the domains of the remaining steps are those of ``order``."""

    def __init__(self, consumer: StreamConsumer, steps: int, B: int, max_views: int, drawcfg, rng, epoch: int,
                 log_path: Path | None = None, batch_domains=None) -> None:
        self.consumer, self.steps, self.B, self.max_views = consumer, int(steps), int(B), int(max_views)
        self.drawcfg, self.rng, self.epoch, self.log_path = drawcfg, rng, int(epoch), log_path
        self.order = None
        self.skip = 0
        if batch_domains:      # sampler_v3.plan_epoch_balanced, mixed=False, alpha 0: equal steps among the domains
            from sampler_v3 import _largest_remainder
            doms = sorted(batch_domains)
            alloc = _largest_remainder(self.steps, {d: 1.0 / len(doms) for d in doms})
            order = [d for d in doms for _ in range(alloc[d])]
            self.order = [order[int(i)] for i in self.rng.permutation(len(order))]

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        c = self.consumer
        before = c.stats()
        t0 = time.time()
        c.c["seq_used_min"] = c.c["seq_used_max"] = None

        def make(i: int) -> tuple:
            """(plan, log rows of its new views), the rows removed from ``c._log_rows``."""
            k = len(c._log_rows)
            plan = c.plan(self.B, self.max_views, self.drawcfg, self.rng, self.order[i] if self.order else None,
                          self.epoch)
            rows = c._log_rows[k:]
            del c._log_rows[k:]
            return plan, rows
        n = n_logged = 0
        s0 = min(int(self.skip), self.steps)
        try:
            for _ in range(s0):
                yield None
            nxt = make(s0) if s0 < self.steps else None
            for i in range(s0, self.steps):
                cur, rows = nxt
                nxt = make(i + 1) if i + 1 < self.steps else None
                c._log_rows += rows               # only the views of the plans given to the trainer go in the log
                n_logged += len(rows)
                n += 1
                yield cur
        finally:
            if self.log_path is not None:
                after = c.stats()
                row = {"epoch": self.epoch, "plans_yielded": n, "seconds": time.time() - t0,
                       **{k: after[k] for k in ("seq_used_min", "seq_used_max", "seq_mod_seen", "pool_groups", "pool_shards",
                                                "reuse_factor", "mean_age_s", "age_max_s", "rank", "reuse_cap",
                                                "reuse_hard")},
                       **{f"d_{k}": after[k] - before[k] for k in ("uses", "unique_views_used", "views_seen",
                                                                    "groups_seen", "views_evicted_unused",
                                                                    "groups_evicted_unused", "over_reuse_groups",
                                                                    "wait_s", "serve_s", "plan_s", "batches_mixed",
                                                                    "batches_mixed_sources")},
                       "by_domain": after["by_domain"], "by_label": after["by_label"],
                       "batches_by_domain": after["batches_by_domain"],
                       "batches_by_sources": after["batches_by_sources"]}
                row["reuse_epoch"] = row["d_uses"] / max(row["d_unique_views_used"], 1)     # steady-state reuse
                if after["uses_by_ring"]:
                    row["uses_by_ring"] = after["uses_by_ring"]
                if "mirror" in after:
                    row["mirror"] = after["mirror"]
                if c.log_views:
                    row["views_logged"] = n_logged
                with open(self.log_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")

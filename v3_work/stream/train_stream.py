#!/usr/bin/env python
"""Trainer v3 with ``--stream``: the training batches from the producers' ring buffer (pipeline P1).

    experiments/run.sh v3_work/stream/train_stream.py --stream /tmp/$SLURM_JOB_ID/stream --total-steps 2000 \
        --steps-per-epoch 200 --batch_subjects 16 --max_meshes_per_subject_train 4 ... (flags of train_v3.py)
    torchrun --standalone --nproc-per-node 8 v3_work/stream/train_stream.py --stream ... (DDP)

Why a wrapper and not a flag in v3_work/trainer/train_v3.py: the run directory is a hash of ALL the
arguments (train_v3.make_run_dir), so a new flag in the parser would change the directory of the running ablations
at their resume (preemptible jobs with --requeue) and would make them restart from zero. Here the parser is
that of train_v3 plus the ``--stream*`` flags; without ``--stream`` it is train_v3 as is.

With ``--stream`` only the TRAINING batches change (everything else is train_v3.run: model, loss, optimizer,
EMA, DDP, checkpoint and resume, online eval on the dataset of ``--data_dir``/``--data-spec``/``--store``):
  * ``train_v3.epoch_plans`` -> ``consumer.StreamPlans``: ``--steps-per-epoch`` plans drawn from the ring
    (``--batch_subjects`` distinct identities, up to ``--max_meshes_per_subject_train`` views each, batch
    noise as in v2);
  * the embedder reads the views from the consumer instead of from the dataset;
  * the GT of the batch is ``consumer.StreamGT`` (from the s_i of the views) instead of the matrix of ``--dist_npz``;
  * ``losses_v3.domain_of`` also knows the stream domains (cross-domain weights of the log losses).
Stream statistics per epoch: ``<run_dir>/stream_stats_rank<r>.jsonl``.

Reference GT after E12 (ring of ``producer.py --canonical-gt``):
  * ``--stream-gt fr``: GT-FR (form, mm) on the fly, for the control with the standard head (ctrl-FR);
  * ``--stream-gt sr``: GT-SR (Procrustes) for u and log S_i for s, for ``--head factorized|factorized2``; the stream
    keys take log S_i from the views (``StreamLogCS``), the initial bias of s is the mean of log S over the
    identities of the ring at startup (mean across the ranks); ``--size-mask-domains`` applies with the stream domains;
  * scale: ``--stream-gt-mm`` or, at 0, ``targets.gt_unit`` (geometric mean of the calibrated E12 units).
    ``--gt-scale`` acts only on the GT of ``--dist_npz`` (online eval), not on the stream one;
  * ``--input-norm global``: X in true mm / L0 from the areas of the views (consumer.py), ``--stream-scale 0``;
    ``--scale-table`` and ``--size-table`` remain mandatory for the subjects of the online eval;
  * without an eval dataset (none of ``--data_dir``, ``--data-spec``, ``--store``; train_v3.no_eval_data): no online
    eval and no ``--dist_npz``, ``--scale-table``, ``--size-table`` (empty ``StreamData``), per-epoch checkpoints
    without ``best_by_*``; the monitoring stays that of experiments/massive/heldout.py (open-only variant of the big run,
    weights/FORMA-Open/README.md; the GT space is chosen by ``FORMA_UGT_SPACE``, v3_work/unified_gt/ugt.py).
Several nodes (torchrun with rendezvous, one ring per node): the shards are split among the ranks of the node
(LOCAL_RANK, LOCAL_WORLD_SIZE); the producers of different nodes must be started with different seeds. ``--stream-extra``:
shared rings (shared storage) of CPU-only producers on other nodes, split by the global rank.
Release: ``--stream-sources open_core`` trains on the open core only; ``--stream-log-views`` records every used view
with its provenance (producer.py --provenance), from which regen.py regenerates it.

Recipe of the decisive arms (C3F/C3M), made explicit with ``--stream`` (10 October, internal review of the massive run):
  * batch: ``--stream-batch-domains single`` (default) = single-domain batches, equal epoch steps among the
    domains of ``--stream-sources`` (consumer.StreamPlans), as ``--sampler balanced --domain-alpha 0
    --batch-domains single`` of train_v3, which do not act with the stream; ``mixed`` = domains mixed in the batch
    (the v2 loss weighs the cross-domain pairs equally), only if requested;
  * lr: one of ``--lr-constant`` (C3M), ``--lr-steps``, ``--plateau-patience`` is mandatory;
  * ``--size-mask-domains``: only domains among the sources (``bfm``, BFM REMESH, masks nothing in the stream);
  * ``--stream-log-batches N``: domain and sources of the identities of the first N batches per rank,
    ``<run_dir>/batch_domains_rank<r>.csv``;
  * ``--stream-rot 0``: no rotation at each use, like C3M (which rotates only in the ``rotation`` noise mode,
    ``--rigid_rot_deg 12`` of the v1 recipe, equal here).

Restartable runs (``FORMA_PREEMPT_SAVE=1``, an environment variable and not a flag: the hash of the run dir does not change; set by
massive_node.sh with STREAM_PREEMPTIBLE=1, the default, also in the main run):
  * preemption, ``scontrol requeue`` and scancel send SIGTERM ONLY to the head of each task (the batch script and
    massive_node.sh on each node; proctrack/cgroup, measured on 11 October: not the children) and SIGKILL to all after KillWait
    (30 s; GraceTime 0 on the <partition> partition); massive_node.sh forwards the SIGTERM to the trainer (run.sh ->
    singularity -> torchrun -> rank). On SIGTERM each rank records the signal and moves stdout/stderr to
    ``<run_dir>/preempt_rank<r>.log`` (the pipe to train.log dies with the step); after the current step the ranks
    agree (all_max, one reduction per step: also those that did not receive the signal) and write the
    resume checkpoint of train_v3 (last.pth with weights, optimizer, EMA, step, epoch, batch within the epoch and
    accumulators; rng_rank<r>.pt with the CPU and CUDA generators of each rank, and with it the log of the used views of the
    rank), close the stream epoch (statistics row) and all exit with os._exit(143);
  * resume: ``--resume auto`` of train_v3 from last.pth; the already executed plans of the epoch are NOT drawn from the ring
    (StreamPlans.skip). The stream does not rewind: the ring restarts empty with producers on new seeds
    (massive_node.sh: + 100000 x segment), so reuse counters and pool restart from zero on new identities; the
    data after the resume are fresh, not those the run would have seen without interruption (weights, optimizer,
    step, lr, trainer generators and --scale-aug scales are);
  * mandatory resume (``FORMA_EXPECT_RESUME=1``: massive_node.sh at each restart or continuation): without last.pth
    in the run dir of this launch line, an error listing the run dirs that have it, instead of silently restarting
    from zero; with ``FORMA_CHECK_RESUME_ONLY=1`` only the check (massive_node.sh, before the first attempt).
Log of the used views (``--stream-log-views``) consistent with the checkpoints: the rows of a plan enter when the
plan is passed to the trainer (consumer.StreamPlans: the next plan, already drawn, does not) and each rank writes them together with
its rng_rank<r>.pt (save_last of train_v3: at each resume checkpoint and at the end of the epoch) in
``views_used/rank<r>_e<epoch>_s<step>.npz``; at the resume rank 0 removes the logs beyond the step of the checkpoint
(process died between the log and last.pth) and the interrupted writes. A crash loses the rows after the last
checkpoint, like the steps.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAINER = THIS_DIR.parent / "trainer"
for _p in (TRAINER, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import train_v3 as tv  # noqa: E402

STREAM: dict = {}


def build_parser():
    p = tv.build_parser()
    g = p.add_argument_group("stream (v3_work/stream)")
    g.add_argument("--stream", default="", help="ring directory of the producers (producer.py --ring)")
    g.add_argument("--stream-reuse", type=float, default=4.0,
                   help="SOFT cap on the uses of an identity: beyond it, only if the eligible ones are not enough (the least used)")
    g.add_argument("--stream-reuse-hard", action="store_true",
                   help="HARD cap: the batch waits for fresh identities from the producers instead of reusing beyond the cap")
    tv.LATER_DEFAULTS["stream_reuse_hard"] = False      # out of the run dir hash at the default
    g.add_argument("--stream-geom-only", action="store_true",
                   help="ring of views without operators (producer.py --geom-only): centre of the global input with the mass "
                        "weights instead of --area-weights (which would need the eigenvectors); only _pure backbones, "
                        "which recentre by true area (point_v3), hence the same model input")
    tv.LATER_DEFAULTS["stream_geom_only"] = False       # out of the run dir hash at the default
    g.add_argument("--stream-rot", default="30,15,10",
                   help="maximum yaw,pitch,roll in degrees at each use (one value = all three; 0 = none, like C3M)")
    g.add_argument("--stream-scale", type=float, default=0.1, help="uniform scale in 1 +- s at each use")
    g.add_argument("--stream-min-groups", type=int, default=0, help="identities in the ring before starting")
    g.add_argument("--stream-wait-s", type=float, default=1800.0)
    g.add_argument("--stream-prefetch", type=int, default=4, help="threads preparing the next batch")
    g.add_argument("--stream-gt-mm", type=float, default=0.0,
                   help="physical units per GT unit (mm; d_P with --stream-gt sr). 0 = unified: its maximum; "
                        "fr/sr: targets.gt_unit")
    g.add_argument("--stream-extra", default="",
                   help="extra rings, comma separated (e.g. a ring shared on shared storage by CPU-only producers): "
                        "read by all ranks, shards split by the global rank")
    g.add_argument("--stream-extra-refresh-s", type=float, default=10.0, help="re-reading of the extra directories")
    g.add_argument("--stream-extra-mirror-threads", type=int, default=1, help="parallel copies per rank")
    g.add_argument("--stream-extra-mirror", default="",
                   help="local directory (on /tmp) where one thread per rank copies the shards of the extra rings before "
                        "use (recommended with shared storage: reading directly costs ~2 s per step)")
    g.add_argument("--stream-sources", default="",
                   help="only the groups of these sources (presets of sources.SOURCE_PRESETS, e.g. open_core, or domains)")
    g.add_argument("--stream-log-views", action="store_true",
                   help="log of the used views with the provenance: <run_dir>/views_used/*.npz (views_log.py)")
    g.add_argument("--stream-gt", default="unified", choices=["unified", "fr", "sr"],
                   help="GT of the batch: unified (s_i) or E12 GT (producer.py --canonical-gt)")
    g.add_argument("--stream-batch-domains", default="single", choices=["single", "mixed"],
                   help="single: single-domain batches, equal steps among the domains of --stream-sources (C3F/C3M); "
                        "mixed: domains mixed in the batch")
    g.add_argument("--stream-log-batches", type=int, default=0,
                   help="domain of the identities of the first N batches of the rank in <run_dir>/batch_domains_rank<r>.csv")
    return p


def shard_split(rank: int, world: int) -> tuple[int, int]:
    """(rank, number of ranks) among which to split the shards: all on one node, those of the node on several nodes."""
    import os
    lw = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if lw != world:
        return int(os.environ.get("LOCAL_RANK", rank)), lw
    return rank, world


def consumer():
    if "consumer" not in STREAM:
        from common import dist_info
        from consumer import StreamConsumer, StreamGT
        import sources
        args = STREAM["args"]
        rank, world, _ = dist_info()
        sp = sources.Unified()
        if args.stream_gt == "unified":
            gt_mm = float(args.stream_gt_mm) or sources.gt_scale_mm()
        else:
            import targets
            gt_mm = float(args.stream_gt_mm) or targets.gt_unit(args.stream_gt)
        STREAM["gt"] = StreamGT(sp.A, gt_mm)
        sr, sw = shard_split(rank, world)
        STREAM["consumer"] = StreamConsumer(
            args.stream, rank=rank, world=world, reuse=args.stream_reuse, seed=args.seed,
            input_norm=args.input_norm, area_weights="mass" if args.stream_geom_only else args.area_weights,
            rot_deg=[float(x) for x in args.stream_rot.split(",")], scale=args.stream_scale,
            min_groups=args.stream_min_groups, wait_s=args.stream_wait_s, prefetch=args.stream_prefetch,
            gt=STREAM["gt"], gt_kind=args.stream_gt, global_unit_mm=args.global_unit_mm, global_ops=args.global_ops,
            shard_rank=sr, shard_world=sw, extra_refresh_s=args.stream_extra_refresh_s,
            extra_rings=[(r, rank, world) for r in args.stream_extra.split(",") if r],
            domains=sources.parse_sources(args.stream_sources) if args.stream_sources else None,
            log_views=args.stream_log_views, extra_mirror=args.stream_extra_mirror,
            mirror_threads=args.stream_extra_mirror_threads,
            batch_log=STREAM["run_dir"] / f"batch_domains_rank{rank}.csv", log_batches=args.stream_log_batches,
            reuse_hard=args.stream_reuse_hard)
        STREAM["log"] = STREAM["run_dir"] / f"stream_stats_rank{rank}.jsonl"
        unit = {"unified": "mm (unified)", "fr": "mm (E12 GT-FR)", "sr": "d_P (E12 GT-SR)"}[args.stream_gt]
        cap = (f"HARD cap {args.stream_reuse:g} uses per identity (the batch waits for the producers"
               if args.stream_reuse_hard else
               f"SOFT cap {args.stream_reuse:g} uses per identity (beyond the cap the least used if the eligible ones "
               f"are not enough: over_reuse_groups")
        tv.log0(f"[stream] ring {args.stream}: rank {rank}/{world} (shards {sr} of {sw}), reuse: {cap}; reuse "
                f"measured per epoch and cumulative in stream_stats_rank<r>.jsonl), rotation "
                f"{args.stream_rot} degrees, scale +-{args.stream_scale:g}, GT "
                f"{args.stream_gt} on the fly ({gt_mm:.6g} {unit} per unit), input_norm={args.input_norm}"
                + (f", extra rings {args.stream_extra}" if args.stream_extra else "")
                + (f", sources {sources.parse_sources(args.stream_sources)}" if args.stream_sources else "")
                + (", log of the used views" if args.stream_log_views else "")
                + (", GEOMETRY ONLY (centre with the mass weights)" if args.stream_geom_only else ""))
        tv.log0(f"[stream] batch: {args.batch_subjects} identities x <= {args.max_meshes_per_subject_train} views per "
                + ("rank, single domain, equal steps among " + ",".join(batch_domains(args))
                   if args.stream_batch_domains == "single"
                   else "rank, domains MIXED in the batch (--stream-batch-domains mixed)")
                + (f"; --size-mask-domains {args.size_mask_domains}" if args.size_mask_domains else ""))
    return STREAM["consumer"]


def batch_domains(args) -> list | None:
    """Domains among which to split the single-domain batches (None = mixed batches)."""
    if args.stream_batch_domains != "single":
        return None
    import sources
    return sorted(sources.parse_sources(args.stream_sources))


# --- preemptible runs (FORMA_PREEMPT_SAVE=1) --------------------------------------------------------------

PREEMPT: dict = {}
PREEMPT_RC = 143


class _Preempted(Exception):
    pass


def install_preempt(rank: int) -> None:
    """SIGTERM: records the signal (the step loop does the saving) and moves stdout/stderr to a file."""
    import signal

    def on_term(signum, frame) -> None:
        if "sig" in PREEMPT:
            return
        PREEMPT.update(sig=int(signum), t=time.time(), step=int(tv.STATE["steps"]))
        try:
            fd = os.open(str(STREAM["run_dir"] / f"preempt_rank{rank}.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        except OSError:
            fd = os.open(os.devnull, os.O_WRONLY)
        for f in (sys.stdout, sys.stderr):
            try:
                f.flush()
            except (OSError, ValueError):
                pass
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.write(1, f"[preempt] {time.strftime('%F %T')} rank {rank}: signal {signum} at step {PREEMPT['step']}, "
                    f"checkpoint after the current step\n".encode())

    signal.signal(signal.SIGTERM, on_term)


def preempt_train_epoch(orig):
    """train_v3.train_epoch with the saving on signal and the resume without drawing the skipped plans.

    ``saver`` of train_v3.run writes last.pth when ``args.ckpt_minutes`` have passed since the last one (decided together
    by the ranks): after a signal on any rank (all_max) it is called with the threshold at ~0, so all save
    at the same step, then the epoch is left."""
    def run_epoch(args, plans, *a, start_batch=0, partial=None, saver=None, **kw):
        if start_batch:
            getattr(plans, "plans", plans).skip = int(start_batch)     # ProfiledPlans -> StreamPlans
        fn = saver
        if saver is not None:
            def fn(next_batch, partial_) -> None:
                if tv.all_max(float("sig" in PREEMPT)) > 0:
                    ck = args.ckpt_minutes
                    args.ckpt_minutes = 1e-9
                    try:
                        saver(next_batch, partial_)
                    finally:
                        args.ckpt_minutes = ck
                    raise _Preempted()
                saver(next_batch, partial_)
        stopped = False
        try:
            return orig(args, plans, *a, start_batch=start_batch, partial=partial, saver=fn, **kw)
        except _Preempted:
            stopped = True
        # outside the except the traceback is free: the plan generator closes (epoch statistics; the
        # log of the used views is already written with the checkpoint)
        import gc
        gc.collect()
        PREEMPT["exit"] = True          # also on the ranks that did not receive the signal: os._exit in main
        got = (f"signal {PREEMPT['sig']} received at step {PREEMPT['step']}, {time.time() - PREEMPT['t']:.1f}s ago"
               if "t" in PREEMPT else "signal received by another rank")
        tv.log0(f"[preempt] resume checkpoint at step {tv.STATE['steps']} ({got}): exiting with {PREEMPT_RC}")
        raise SystemExit(PREEMPT_RC)
    return run_epoch


# --- log of the used views (--stream-log-views), written with the resume checkpoints ------------------------

def views_log_save(orig):
    """train_v3._save that, after rng_rank<r>.pt (save_last: each rank, at each resume checkpoint and at the end of the epoch),
    writes the rank's log: the views of the plans trained up to that step (consumer.StreamPlans)."""
    def save(obj, path) -> None:
        orig(obj, path)
        c = STREAM.get("consumer")
        if c is not None and Path(path).name == f"rng_rank{c.rank}.pt":
            c.flush_log(STREAM["run_dir"] / "views_used"
                        / f"rank{c.rank:03d}_e{STREAM.get('epoch', 0):05d}_s{int(obj['step']):09d}.npz")
    return save


def prune_views_log(step: int) -> None:
    """Resume (rank 0, before any rank writes: the first checkpoint follows the first step): away the logs beyond the
    step of the checkpoint (process died between the log and last.pth) and the interrupted writes (.tmp.npz)."""
    import re
    gone = []
    for p in sorted((STREAM["run_dir"] / "views_used").glob("rank*_e*.npz")):
        m = re.search(r"_s(\d+)\.npz$", p.name)
        if p.name.endswith(".tmp.npz") or (m is not None and int(m.group(1)) > step):
            p.unlink()
            gone.append(p.name)
    if gone:
        tv.log0(f"[stream] resume at step {step}: removed {len(gone)} view logs beyond the checkpoint "
                f"{gone[:6]}")


def check_resume(args) -> None:
    """Restart or continuation (FORMA_EXPECT_RESUME=1, massive_node.sh): the run dir must have last.pth, otherwise
    an error instead of silently restarting from zero (run dir changed: launch line, ring, code; or no
    checkpoint before the interruption)."""
    last = STREAM["run_dir"] / "checkpoints" / "last.pth"
    if args.resume != "auto" or last.exists():
        return
    have = sorted(p.parents[1].name for p in STREAM["run_dir"].parent.glob("*/checkpoints/last.pth"))
    raise SystemExit(f"[resume] ERROR: resume expected (restart or continuation) but {last} is missing; run dirs with last.pth "
                     f"in {STREAM['run_dir'].parent}: {have or 'none'}. Not restarting from zero: same launch line "
                     f"(STREAM_OUT, STREAM_RUN_TAG, variables) or a new STREAM_OUT")


def stream_epoch_plans(args, data, epoch, S, steps, B, drawcfg, seed_r):
    from consumer import StreamPlans
    if "epoch" not in STREAM and args.stream_log_views and data.rank == 0:
        prune_views_log(int(tv.STATE["steps"]))        # first epoch of this process: after a possible resume
    STREAM["epoch"] = int(epoch)
    rng = np.random.default_rng(int(seed_r) + 977 + int(epoch))
    plans = StreamPlans(consumer(), steps, B, int(args.max_meshes_per_subject_train), drawcfg, rng, epoch,
                        STREAM["log"], batch_domains=batch_domains(args))
    return ProfiledPlans(plans) if PROF else plans


# --- step profile (FORMA_STREAM_PROFILE=1): timings per phase, with CUDA synchronization --------------------

PROF: dict = {}


class ProfiledPlans:
    """StreamPlans with the time spent drawing the next plan (data wait in the main thread)."""

    def __init__(self, plans) -> None:
        self.plans = plans

    def __len__(self) -> int:
        return len(self.plans)

    def __iter__(self):
        it = iter(self.plans)
        while True:
            t0 = time.perf_counter()
            try:
                plan = next(it)
            except StopIteration:
                return
            PROF["cur"]["data"] += time.perf_counter() - t0
            yield plan


def install_profile(run_dir: Path, rank: int) -> None:
    """Timings per step in <run_dir>/profile_rank<r>.csv: plan (data), forward (with the serving of the views:
    serve = wait for the samples prepared in threads), backward (with the DDP all_reduce and the wait for the slowest
    rank), optimizer, rest (loss, EMA, log, checkpoint), total between two steps."""
    import torch
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    PROF.update(cur={k: 0.0 for k in ("data", "fwd", "serve", "bwd", "opt")}, t_last=None, step=0,
                path=run_dir / f"profile_rank{rank}.csv")
    with open(PROF["path"], "w") as fh:
        fh.write("step,data,fwd,serve,bwd,opt,rest,total\n")

    def timed(key, fn):
        def wrap(*a, **kw):
            sync()
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            sync()
            PROF["cur"][key] += time.perf_counter() - t0
            return out
        return wrap

    torch.Tensor.backward = timed("bwd", torch.Tensor.backward)
    step0 = torch.optim.Adam.step

    def opt_step(self, *a, **kw):
        sync()
        t0 = time.perf_counter()
        out = step0(self, *a, **kw)
        sync()
        now = time.perf_counter()
        c = PROF["cur"]
        c["opt"] += now - t0
        if PROF["t_last"] is not None:
            total = now - PROF["t_last"]
            rest = total - sum(c[k] for k in ("data", "fwd", "bwd", "opt"))
            with open(PROF["path"], "a") as fh:
                fh.write(f"{PROF['step']},{c['data']:.4f},{c['fwd']:.4f},{c['serve']:.4f},{c['bwd']:.4f},"
                         f"{c['opt']:.4f},{rest:.4f},{total:.4f}\n")
        PROF["t_last"], PROF["step"] = now, PROF["step"] + 1
        PROF["cur"] = {k: 0.0 for k in c}
        return out

    torch.optim.Adam.step = opt_step


class StreamLogCS:
    """log S_i (mm) for the factorized head: the stream keys from the views (StreamGT.log_s), the other
    subjects (online eval) from the ``--size-table`` table."""

    def __init__(self, table: dict) -> None:
        self.table = table

    def __getitem__(self, sid: str) -> float:
        gt = STREAM.get("gt")
        if gt is not None and sid in gt.log_s:
            return gt.log_s[sid]
        if sid in self.table:
            return self.table[sid]
        raise KeyError(f"{sid}: log S missing (ring without producer.py --canonical-gt?)")

    def __contains__(self, sid: str) -> bool:
        gt = STREAM.get("gt")
        return (gt is not None and sid in gt.log_s) or sid in self.table


def stream_size_init() -> float:
    """Mean of log S over the identities of the ring at startup (rank pool, then mean across the ranks)."""
    c = consumer()
    c.refresh()
    t0 = time.time()
    c._wait_for(max(int(STREAM["args"].batch_subjects), 32))
    print(f"[stream] rank {c.rank}: {len(c.pool)} groups in the pool after {time.time() - t0:.0f}s of waiting", flush=True)
    logs = []
    for seq, g in c.pool:
        hg = c.readers[seq].groups[g]
        if "S" not in hg:
            raise SystemExit(f"{c.readers[seq].path}: shard without S (producer.py --canonical-gt)")
        logs.append(float(np.log(hg["S"])))
    v = tv.all_mean(float(np.mean(logs)))
    tv.log0(f"[stream] initial bias of s: mean of log S over {len(logs)} identities of rank 0 and mean across the ranks = "
            f"{v:.4f} (S = {np.exp(v):.1f} mm)")
    return v


def install() -> None:
    """The ``--stream`` hooks in the train_v3 module (only in this process)."""
    import factorized_v3
    import losses_v3
    import model_v3
    from common import domain_of

    class StreamData(tv.Data):
        def __init__(self, args, rank, world) -> None:
            if tv.no_eval_data(args):        # no eval dataset: only what the stream training reads
                self.args, self.rank, self.world, self.no_eval = args, rank, world, True
                self.dataset, self.subj_map, self.gt, self.name_to_idx = None, {}, None, {}
                self.train, self.held, self.online, self.extra = [], [], [], {}
                self.gt_shape = self.n2i_shape = self.blocks = self.pending = None
                self.log_cs, self.size_init = {}, 0.0
            else:
                super().__init__(args, rank, world)
            if args.head in factorized_v3.FACTORIZED:
                self.log_cs = StreamLogCS(self.log_cs)
                self.size_init = stream_size_init()

        def setup(self, epochs: int) -> None:
            if not self.no_eval:
                super().setup(epochs)

    class StreamEmbedder(model_v3.StepEmbedder):
        def bind(self, dataset, perturbation) -> None:
            super().bind(consumer(), perturbation)

        def forward(self, *a, **kw):
            if not PROF:
                return super().forward(*a, **kw)
            import torch
            torch.cuda.synchronize()
            t0, s0 = time.perf_counter(), consumer().c["serve_s"]
            out = super().forward(*a, **kw)
            torch.cuda.synchronize()
            PROF["cur"]["fwd"] += time.perf_counter() - t0
            PROF["cur"]["serve"] += consumer().c["serve_s"] - s0
            return out

    def stream_step_batch(**kw):
        kw["gt"], kw["name_to_idx"] = STREAM["gt"], STREAM["gt"].name_to_idx
        return losses_v3.StepBatch(**kw)

    def stream_domain_of(sid: str) -> str:
        gt = STREAM.get("gt")
        if gt is not None and sid in gt.domain:
            return gt.domain[sid]
        return domain_of(sid)

    tv.epoch_plans = stream_epoch_plans
    if STREAM["args"].stream_log_views:
        tv._save = views_log_save(tv._save)
    if os.environ.get("FORMA_PREEMPT_SAVE", "0") == "1":
        tv.train_epoch = preempt_train_epoch(tv.train_epoch)
    tv.StepEmbedder = StreamEmbedder
    tv.StepBatch = stream_step_batch
    tv.Data = StreamData
    losses_v3.domain_of = stream_domain_of
    factorized_v3.domain_of = stream_domain_of      # --size-mask-domains with the stream domains


def check_stream_recipe(args) -> None:
    """The choices that must be explicit with the stream (no silent defaults different from the arms)."""
    if not (args.lr_steps or args.plateau_patience is not None or args.lr_constant):
        raise SystemExit("--stream: explicit lr scheduler: --lr-constant (C3F/C3M), --lr-steps or "
                         "--plateau-patience")
    if args.batch_domains != "single":
        raise SystemExit("--stream: --batch-domains does not act on the stream, use --stream-batch-domains")
    if args.domain_alpha != 0:
        raise SystemExit("--stream: only --domain-alpha 0 (equal steps among the domains)")
    if args.stream_batch_domains == "single" and not args.stream_sources:
        raise SystemExit("--stream-batch-domains single requires --stream-sources (the domains among which to split the batches)")
    if args.size_mask_domains:
        import sources
        have = set(sources.parse_sources(args.stream_sources)) if args.stream_sources else set(sources.ALL_DOMAINS)
        bad = sorted({d for d in args.size_mask_domains.split(",") if d} - have)
        if bad:
            raise SystemExit(f"--size-mask-domains {bad}: domains absent from the stream sources {sorted(have)}, the "
                             "mask would not act")


def main() -> None:
    import faulthandler
    import signal
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)    # kill -USR1 <pid>: stack without stopping the run
    if float(os.environ.get("FORMA_STACK_DUMP_S", "0") or 0) > 0:   # diagnosis of a hang: stack every N seconds
        faulthandler.dump_traceback_later(float(os.environ["FORMA_STACK_DUMP_S"]), repeat=True)
    signal.signal(signal.SIGTERM, tv._on_term)
    args = build_parser().parse_args()
    tv.check_args(args)
    if args.stream:
        if int(args.total_steps) <= 0 or int(args.steps_per_epoch) <= 0:
            raise SystemExit("--stream requires --total-steps and --steps-per-epoch")
        if not Path(args.stream).is_dir():
            raise SystemExit(f"--stream {args.stream}: directory missing (start producer.py first)")
        if args.head in ("factorized", "factorized2") and args.stream_gt != "sr":
            raise SystemExit("--head factorized*: the GT of u is GT-SR, --stream-gt sr is required")
        if args.stream_geom_only and not (args.backbone.endswith("_pure") and args.input_norm == "global"):
            raise SystemExit("--stream-geom-only: only _pure backbones with --input-norm global (DiffusionNet and the "
                             "non-_pure backbones read the operators)")
        if args.input_norm == "global" and args.stream_scale != 0:
            raise SystemExit("--input-norm global: --stream-scale 0 (the scale would change the size without the "
                             "target; the scale augmentation with target is --scale-aug)")
        check_stream_recipe(args)
        STREAM["args"] = args
        # the run dir BEFORE run() rewrites epochs and save_every in the args (the hash contains them)
        STREAM["run_dir"] = tv.make_run_dir(args)
        if os.environ.get("FORMA_EXPECT_RESUME", "0") == "1":
            check_resume(args)
            if os.environ.get("FORMA_CHECK_RESUME_ONLY", "0") == "1":
                import torch
                last = STREAM["run_dir"] / "checkpoints" / "last.pth"
                pack = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else {}
                print(f"[resume] {STREAM['run_dir'].name}: last.pth at step {pack.get('step')} (epoch "
                      f"{pack.get('epoch')}, batch {pack.get('in_epoch')}), resuming from there", flush=True)
                return
        install()
        if os.environ.get("FORMA_PREEMPT_SAVE", "0") == "1":
            from common import dist_info
            install_preempt(dist_info()[0])
            tv.log0("[preempt] FORMA_PREEMPT_SAVE=1: on SIGTERM resume checkpoint at the current step and exit")
        if os.environ.get("FORMA_STREAM_PROFILE", "0") == "1":
            from common import dist_info
            STREAM["run_dir"].mkdir(parents=True, exist_ok=True)
            install_profile(STREAM["run_dir"], dist_info()[0])
    try:
        tv.run(args)
    finally:
        tv.dv.kill_all()
        if PREEMPT:     # no closing of NCCL and of the threads: the process must finish within KillWait
            for f in (sys.stdout, sys.stderr):
                f.flush()
            os._exit(PREEMPT_RC)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""GPU producer of the P1 pipeline: the same fresh views as producer.py, with operators and discretizations on GPU.

    VENV=.venv_e10 experiments/run.sh v3_work/stream/gpu_producer.py --ring /tmp/$SLURM_JOB_ID/stream --ring-gb 40 \
        --device cuda:0 --cpu-workers 6 --sources release --release --famos-exclude ... --provenance --canonical-gt \
        --expr-frac 0.5 --views 6 --label-draw perm --k-eig 128 --evecs-dtype fp32 --seed 20261009

Same flags as producer.py (those not supported here are an error: --mm-aug, --partial-p, --subdiv) plus the GPU ones.
Writes into the SAME ring and format (ring.Ring.write): the consumer and the trainer do not change. One process per GPU
(``--device``); it runs next to the trainer's rank on the same GPU, or on dedicated GPUs.

Per round (``--ids-per-round`` identities G of ONE domain, drawn with the probabilities of producer.py):
  1. CPU (``--cpu-workers`` fork processes): identity, s_i and E12 GT, ``producer.view_recipe`` (expression,
     discretization, noise seed: the same generator sequence as producer.py), ``prepare_open_surface``;
  2. GPU, per discretization: original and noisy on the working mesh, the others from ONE pool entry per round
     (gpu_views.py: topology of qslim/crop on a model identity, geometry of the new identity), then area 1,
     E10 geometry and eigenvectors of gpu_eig.eig_bk32 in batches of views with the SAME topology: the symbolic analysis
     of cuDSS is cached per (domain, entry, B) and only the numerical factorization is redone;
  3. loader sample on the GPU (gpu_views.pack) and shards of ``--groups-per-shard`` groups in the ring.
Pool: ``--pool-size`` entries per (domain, discretization), built at startup by the CPU processes with their own seeds; every
``--pool-refresh`` rounds a random entry is replaced by a new one (qslim on a new identity), so the topologies
rotate during the run. Provenance (``--provenance``): group seed as in producer.py and, in ``prov["gpu"]``, the pool
entry (seed of the model identity) of each view; the noise of noisy comes from the torch generator, hence regen.py
does NOT regenerate these views bit for bit (declared in the recipe: ``gpu_producer``).
Statistics: ``<ring>/stats/g<device>.json`` and ``--summary`` as in producer.py, with the seconds per phase.
Cross-template views (``--xtemplate p``, as in producer.py): the base mesh remapped on the CPU (xtemplate.apply), then
discretized like the others on a per-pair topology, the pseudo-domain ``A>B`` with its own pool (xtemplate.XTSource;
refreshed like the others) and the mm factor of A.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"        # as in producer.py; also for regen.py (qslim of the up60k is sensitive to the last bit)
# true fp32 in the GEMMs of gpu_eig (the NGC container forces TF32 with this variable): with TF32 the eigenvectors come out
# 0.07-0.1 degrees from eigsh instead of 0.01 (measured on A10)
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import defaultdict, deque  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import producer as P  # noqa: E402
import sources as S  # noqa: E402
import xtemplate as XT  # noqa: E402
from ring import Ring  # noqa: E402

_W: dict = {}          # state of the CPU processes (fork): configuration, sources, GT


def build_parser() -> argparse.ArgumentParser:
    p = P.build_parser()
    p.description = __doc__.split("\n")[0]
    g = p.add_argument_group("GPU (gpu_producer.py)")
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--producer-index", type=int, default=0,
                   help="index of the producer on the same GPU (distinct seeds and statistics; 0 with one producer per GPU)")
    g.add_argument("--cpu-workers", type=int, default=4, help="CPU processes for identity, GT and working mesh")
    g.add_argument("--ids-per-round", type=int, default=8, help="identities per round (all of the same domain)")
    g.add_argument("--pool-size", type=int, default=6, help="pool entries per (domain, discretization)")
    g.add_argument("--pool-refresh", type=int, default=2, help="every N rounds a new pool entry (0 = never)")
    g.add_argument("--entries-per-round", type=int, default=2,
                   help="distinct pool entries per label in a round (the identities split among the entries)")
    g.add_argument("--prefetch-rounds", type=int, default=3, help="rounds prepared by the CPU in advance")
    g.add_argument("--eigh-threads", type=int, default=4, help="threads for the dense m x m eighs of eig_bk32 on the CPU")
    g.add_argument("--gpu-workers", type=int, default=1,
                   help="rounds in parallel on the GPU (threads with their own streams): the CPU of one round (eigh m x m, cuDSS "
                        "on the host) overlaps with the GPU of the other. Each thread has its own cuDSS cache (memory x N): "
                        "on an A10 2 threads give 21.6 views/s against 20.8 and run out of memory (measured)")
    g.add_argument("--cudss-threads", type=int, default=2,
                   help="host threads for the symbolic analysis of cuDSS (8 per process next to the trainer steal CPU)")
    g.add_argument("--max-rate", type=float, default=0.0,
                   help="maximum views/s of this process (0 = no limit): next to the trainer on the same GPU, without "
                        "a limit the producer takes over the GPU (measured on 4 V100: step from ~1 to 4.3 s)")
    g.add_argument("--auto-rate", default="",
                   help="train.log of rank 0 (massive_node.sh: <out>/node0/train.log): the views/s cap starts from "
                        "--max-rate (or 4) and adapts (RateCtl): it rises until the trainer step does not worsen beyond "
                        "--rate-tol, then it goes down")
    g.add_argument("--rate-tol", type=float, default=0.03, help="tolerated worsening of the trainer's s/step")
    g.add_argument("--rate-min", type=float, default=1.0)
    g.add_argument("--rate-max", type=float, default=60.0)
    g.add_argument("--domain-block", type=int, default=1,
                   help="consecutive rounds of the same domain: with --max-cached the factorizations of the domain stay in "
                        "cache. With single-domain batches the ring must hold >= 5 identities of EACH domain: with a single "
                        "producer, a 10 GiB ring and blocks of 4 the trainer waited for the evicted domains (30 s/step, "
                        "measured on 1 A10); 4 is fine with more producers on the same ring")
    g.add_argument("--cache-gib", type=float, default=0.0,
                   help="budget in GiB of the cached cuDSS factorizations (estimated from the free memory before and after "
                        "each new factorization); 0 = 35%% of the GPU memory (with 25%% on an A10 the LRU eviction "
                        "redid the analysis at almost every batch: 10.7 against 21 views/s, measured)")
    g.add_argument("--max-cached", type=int, default=0,
                   help="cuDSS factorizations cached per thread (0 = all: ~100 MB each with 8 views of 10k, ~14-17 GB "
                        "with pool 4; next to the trainer on a 24 GB GPU it goes OOM)")
    g.add_argument("--profile", action="store_true", help="timings per phase of the eigenvectors (synchronizes: slower)")
    g.add_argument("--eig-bs", type=int, default=16, help="columns per block of the Krylov basis (gpu_eig.eig_bk32)")
    g.add_argument("--eig-m", type=int, default=0, help="columns of the Krylov basis (0 = max(4k, k + 256))")
    return p


def setup(cfg) -> tuple:
    """The configuration of producer.main (subset: no multipliers, partiality, subdivision)."""
    import views as VW
    if cfg.mm_aug or cfg.partial_p > 0 or cfg.subdiv:
        raise SystemExit("gpu_producer: --mm-aug, --partial-p and --subdiv are not supported (use producer.py)")
    if not cfg.canonical_gt:
        raise SystemExit("gpu_producer: --canonical-gt is required (area_mm2 and E12 GT as in the massive run)")
    cfg.partial, cfg.mm_aug_probs = None, {}
    cfg.labels = list(VW.LABELS)
    lw = P.parse_weights(cfg.label_weights, VW.LABELS)
    w = np.asarray([lw.get(k, 0.0) for k in cfg.labels])
    cfg.label_p = w / w.sum()
    domains = S.parse_sources(cfg.sources) if cfg.sources else [d for d in cfg.domains.split(",") if d]
    cfg.expr_frac = P.parse_expr_frac(cfg.expr_frac, domains)
    cfg.subdiv = {}
    cfg.famos_exclude_list = sorted(x for x in cfg.famos_exclude.split(",") if x)
    if cfg.famos_exclude_list and not cfg.release:
        raise SystemExit("--famos-exclude only with --release")
    cfg.code_version = os.environ.get("FORMA_CODE_VERSION", "")
    uni = S.Unified()
    kw = {"release": True, "famos_exclude": cfg.famos_exclude_list} if cfg.release else {}
    if getattr(cfg, "expr_scale", 1.0) != 1.0:
        kw["expr_scale"] = cfg.expr_scale
    srcs = S.build_sources(domains, uni, v_max=cfg.v_max, v_work=cfg.v_work, **kw)
    from targets import CanonTargets
    tg = CanonTargets(srcs)
    cfg.mm_factor = {d: tg.mm_factor(d, srcs[d]) for d in domains}
    XT.configure(cfg, domains)
    for a, bs in cfg.xt_targets.items():    # pseudo-domains A>B of the cross-template views: mm and frame of A
        for b in bs:
            xs = XT.source(srcs[a], a, b, cfg.xtemplate_mode)
            srcs[xs.name] = xs
            cfg.mm_factor[xs.name] = cfg.mm_factor[a]
    if cfg.provenance:
        cfg.recipe = dict(P.recipe(cfg), gpu_producer={"pool_size": cfg.pool_size, "pool_refresh": cfg.pool_refresh,
                                                       "ids_per_round": cfg.ids_per_round,
                                                       "note": "remesh/down8k/up60k/crop topologies from the pool, torch "
                                                               "noise: regen.py does not regenerate bit for bit"})
    sizes = {d: srcs[d].n_id for d in domains}
    if cfg.domain_sizes:
        sizes.update({k: int(v) for k, v in P.parse_weights(cfg.domain_sizes, domains).items()})
    cfg.probs = S.domain_probs(sizes, cfg.alpha)
    return domains, uni, srcs, tg


# --- CPU processes -----------------------------------------------------------------------------------------

def _work_mesh(src, V, F) -> tuple[np.ndarray, np.ndarray]:
    import mesh_ops as mo
    return mo.prepare_open_surface(V, F)


def _group(task) -> dict:
    """A group: identity, GT, working meshes of the views (producer.make_group up to views.make_view excluded; the
    noise of noisy here, with make_noisy as in views.discretize). An error does not stop the producer: empty group."""
    d, key, seed = task
    try:
        return _group_body(d, key, seed)
    except Exception as exc:  # noqa: BLE001
        return {"key": key, "domain": d, "views_raw": [], "t_cpu": 0.0,
                "error": f"{d}: {type(exc).__name__}: {exc}"[:300]}


def _group_body(d: str, key: str, seed) -> dict:
    from make_ict_topologies import make_noisy
    cfg, src, uni, tg = _W["cfg"], _W["srcs"][d], _W["uni"], _W["tg"]
    t0 = time.perf_counter()
    rg = np.random.default_rng(np.random.SeedSequence(list(seed)))
    ident = src.identity(rg)
    Pn = src.neutral_points(ident)
    t = tg(d, Pn)
    g = {"key": f"famos/{ident}" if src.kind == "famos" else key, "domain": d, "s": uni.svec(Pn), "fr": t["fr"],
         "sr": t["sr"], "S": float(t["S"]), "origin": "pure", "views_raw": []}
    xt = XT.draw(getattr(cfg, "xt_recipe", None), seed, cfg.views, d)
    if cfg.provenance:
        doms = [d] + sorted({b for b in xt if b})      # the templates of the cross-template views among the sources
        lic, rank = S.inherited_license(doms)
        g["prov"] = {"seed": [int(x) for x in seed], "sources": doms, "license": lic, "license_rank": rank,
                     "person": ident if src.kind == "famos" else None}
        if src.kind == "mm":
            g["zid"] = np.asarray(ident, dtype=np.float64)
    for i, V, F, tag, label, noise_seed, frame in P.view_recipe(src, ident, rg, cfg, d):
        td = d
        if xt[i]:                      # cross-template view: the base mesh on the connectivity of B, topology A>B
            V, F = XT.apply(d, xt[i], V, F, cfg.xtemplate_mode)
            td = f"{d}>{xt[i]}"
        Vb, Fb = _work_mesh(src, V, F)
        if label == "noisy":
            Vb, Fb = make_noisy(Vb, Fb, seed=int(noise_seed))
        g["views_raw"].append({"vi": i, "V": np.asarray(Vb, dtype=np.float64), "same_topo": bool(
            Fb.shape == _W["base_F"][td].shape and np.array_equal(Fb, _W["base_F"][td])), "expr": tag, "label": label,
            "noise_seed": int(noise_seed), "frame": int(frame), "td": td, "xt": xt[i]})
    g["t_cpu"] = time.perf_counter() - t0
    return g


def _entry(task) -> dict:
    """A pool entry (gpu_views.make_entry, deterministic from the seed: regen.py rebuilds it)."""
    import gpu_views as GV
    d, label, seed = task
    t0 = time.perf_counter()
    e = GV.make_entry(_W["srcs"][d], label, seed)
    if not np.array_equal(e.pop("base_faces"), _W["base_F"][d]):
        raise RuntimeError(f"{d}: the working mesh of the model identity does not have the base topology")
    e.update(domain=d, t_build=time.perf_counter() - t0)
    return e


# --- GPU ------------------------------------------------------------------------------------------------

class GPUState:
    def __init__(self, cfg, domains, base_F, dev) -> None:
        import torch
        import gpu_views as GV
        self.cfg, self.dev = cfg, dev
        self.topo = {d: GV.Topo(base_F[d], dev) for d in domains}
        self.pool: dict = {d: {lab: [] for lab in GV.POOLED} for d in domains}
        self.uid = 0
        self.eigh_pool = ThreadPoolExecutor(max_workers=max(1, cfg.eigh_threads))
        self.lock = threading.Lock()
        self.tl = threading.local()       # cuDSS cache PER THREAD (the cuDSS objects are bound to the thread's handle)
        self.stale: set = set()           # replaced pool entries: each thread closes its factorizations
        self.torch = torch

    def add_entry(self, e: dict, replace: int | None = None) -> None:
        import gpu_eig
        e = self.topo[e["domain"]].upload(e)
        e["uid"] = self.uid
        self.uid += 1
        lst = self.pool[e["domain"]][e["label"]]
        if replace is None:
            lst.append(e)
            return
        with self.lock:
            self.stale.add(lst[replace]["uid"])
            lst[replace] = e

    @property
    def cache(self) -> dict:
        """The cuDSS cache of the current thread, without the replaced pool entries."""
        import gpu_eig
        c = getattr(self.tl, "cache", None)
        if c is None:
            c = self.tl.cache = {}
        with self.lock:
            stale = set(self.stale)
        sizes = self._sizes()
        for k in [k for k in c if (k[0] if isinstance(k[0], tuple) else k)[1] in stale]:
            gpu_eig.close_cache({k: c.pop(k)})
            sizes.pop(k, None)
        return c

    def _sizes(self) -> dict:
        if not hasattr(self.tl, "sizes"):
            self.tl.sizes = {}
        return self.tl.sizes

    def evict(self, need: int = 0, keep=None, everything: bool = False) -> int:
        """LRU eviction of the thread's cache until the estimated bytes + ``need`` fit in the budget (--cache-gib) and the
        entries within the cap (--max-cached); the base keys (working mesh, uid -1) stay, except with ``everything``."""
        import gpu_eig
        c, sizes = self.cache, self._sizes()
        budget = self.cfg.cache_gib * 2 ** 30 if self.cfg.cache_gib > 0 else float("inf")
        n = 0
        for k in list(c):
            base = (k[0] if isinstance(k[0], tuple) else k)[1] == -1
            over = sum(sizes.values()) + need > budget or (self.cfg.max_cached and len(c) >= self.cfg.max_cached)
            if not (everything or over):
                break
            if k == keep or (base and not everything):
                continue
            gpu_eig.close_cache({k: c.pop(k)})
            sizes.pop(k, None)
            n += 1
        return n

    def touch(self, key) -> None:
        """LRU: the used key goes to the end (dict in insertion order)."""
        c = self.cache
        for k in (key, (key, "f64")):
            if k in c:
                c[k] = c.pop(k)


def round_views(gs: GPUState, d: str, groups: list, rng: np.random.Generator, st: dict) -> list:
    """The views of a round: per discretization one batch (original + noisy together: same topology), the others on ONE
    pool entry drawn for the round. Returns the groups with ``views`` [(array, meta)] as producer.make_group."""
    import gpu_views as GV
    cfg = gs.cfg
    todo: dict = {}
    for gi, g in enumerate(groups):
        if g.get("error"):
            st["failures"] += cfg.views
            st["last_failure"] = g["error"]
        for v in g["views_raw"]:
            if not v["same_topo"]:
                st["failures"] += 1
                st["last_failure"] = f"{d}: working mesh with another topology (prepare_open_surface)"
                continue
            todo.setdefault((v["td"], "base" if v["label"] in GV.BASE else v["label"]), []).append((gi, v))
    out = {gi: [] for gi in range(len(groups))}
    for (td, lab), items in todo.items():
        # original and noisy in the same batch (same topology); the others on ``--entries-per-round`` distinct pool
        # entries, the identities of the round split among the entries (a label is not shared by the whole round). td: the
        # domain, or the pseudo-domain A>B of the cross-template views
        if lab == "base":
            batches = [(None, items)]
        else:
            lst = gs.pool[td][lab]
            k = max(1, min(cfg.entries_per_round, len(lst), len(items)))
            pick = rng.choice(len(lst), size=k, replace=False)
            batches = [(lst[int(pick[j])], items[j::k]) for j in range(k)]
        res = []
        for entry, its in batches:
            parts = [(sub, [(gi, v) for gi, v in its if v["label"] == sub])
                     for sub in (GV.BASE if lab == "base" else (lab,))]
            parts = [p for p in parts if p[1]]
            try:
                res += gs_batch_multi(gs, td, entry, parts, st)
            except Exception as exc:  # noqa: BLE001  (the batch is repeated view by view: only the broken views are lost)
                st["batch_retries"] = st.get("batch_retries", 0) + 1
                st["last_failure"] = f"{d}/{lab} (batch): {type(exc).__name__}: {exc}"[:300]
                for sub, sel in parts:
                    for one in sel:
                        try:
                            res += gs_batch_multi(gs, td, entry, [(sub, [one])], st)
                        except Exception as exc1:  # noqa: BLE001
                            st["failures"] += 1
                            st["last_failure"] = f"{d}/{sub}: {type(exc1).__name__}: {exc1}"[:300]
        for (gi, v), (arr, area, entry) in res:
            F = gs.topo[td].F if entry is None else entry["faces"]
            arr["faces"] = F
            meta = {"label": XT.label_of(v["label"], v["xt"]), "n": int(len(arr["verts"])), "m": int(len(F)), "k": int(len(arr["evals"])),
                    "nx": int(len(arr["gxv"])), "ny": int(len(arr["gyv"])), "evecs_f": True,
                    "evecs_dtype": cfg.evecs_dtype, "area_mm2": area, "expr": v["expr"]}
            if cfg.evecs_dtype != "fp32":
                arr["evecs"] = arr["evecs"].astype(np.float16)
            if cfg.provenance:
                meta.update(vi=v["vi"], noise_seed=v["noise_seed"], frame=v["frame"])
            out[gi].append((v["vi"], arr, meta, None if entry is None else entry["seed"]))
            st["by_label"][meta["label"]] = st["by_label"].get(meta["label"], 0) + 1
            st["verts"] += meta["n"]
            st["views"] += 1
    res = []
    for gi, g in enumerate(groups):
        vs = sorted(out[gi], key=lambda x: x[0])
        if not vs:
            continue
        h = {k: g[k] for k in ("key", "domain", "s", "fr", "sr", "S", "origin") if k in g}
        if "prov" in g:
            h["prov"] = dict(g["prov"], gpu={"pool_seed": [x[3] for x in vs]})
        if "zid" in g:
            h["zid"] = g["zid"]
        h["views"] = [(a, m) for _, a, m, _ in vs]
        res.append(h)
    st["by_domain"][d] = st["by_domain"].get(d, 0) + sum(len(h["views"]) for h in res)
    return res


def gs_batch_multi(gs: GPUState, d: str, entry, parts: list, st: dict) -> list:
    """One or more subsets (label, views) with the same topology in ONE batch of operators."""
    torch = gs.torch
    topo = gs.topo[d]
    coords, items = [], []
    for sub, sel in parts:
        Vb = torch.as_tensor(np.stack([v["V"] for _, v in sel]), device=gs.dev)
        coords.append(topo.view_coords(Vb, sub, entry, [v["noise_seed"] for _, v in sel]))
        items += sel
    X = torch.cat(coords)
    return [(it, (a, ar, entry)) for it, (a, ar) in zip(items, gs_batch_coords(gs, d, entry, X, st, parts[0][0]))]


def torch_free(gs) -> int:
    """Free memory of the device minus the torch reserve of this process (the cuDSS cache is outside torch)."""
    gs.torch.cuda.synchronize(gs.dev)
    return gs.torch.cuda.mem_get_info(gs.dev)[0] + gs.torch.cuda.memory_reserved(gs.dev) - gs.torch.cuda.memory_allocated(gs.dev)


def gs_batch_coords(gs: GPUState, d: str, entry, X, st: dict, label: str = "") -> list:
    import gpu_eig
    import gpu_ops as G
    import gpu_views as GV
    t0 = time.perf_counter()
    F = gs.topo[d].F if entry is None else entry["faces"]
    Vn, A = GV.area_normalize(X, F)
    geo = G.geometry_batch([{"verts": Vn[b].cpu().numpy(), "faces": F} for b in range(len(X))], gs.dev, wiggle=True)
    G._sync()
    t1 = time.perf_counter()
    key = (d, -1 if entry is None else entry["uid"], len(X))
    # fp32 solves except for up60k: with FLAME (V 4.5k) the fp32 basis always degenerates and everything would be redone in fp64
    sdt = gs.torch.float64 if label == "up60k" else None
    es = {"profile": bool(gs.cfg.profile)}
    cache = gs.cache
    sizes = gs._sizes()
    fresh = key not in cache
    if fresh:
        st["evictions"] = st.get("evictions", 0) + gs.evict(need=int(np.mean(list(sizes.values()))) if sizes else 0)
    free0 = torch_free(gs)
    kw = dict(solve_dtype=sdt, cache=cache, key=key, cpu_eigh=True, eigh_pool=gs.eigh_pool, bs=gs.cfg.eig_bs,
              m=gs.cfg.eig_m or None, host_threads=gs.cfg.cudss_threads, stats=es)
    try:
        eig = gpu_eig.eig_bk32(geo, gs.cfg.k_eig, **kw)
    except RuntimeError as exc:
        if "status 2" not in str(exc):           # CUDSS_STATUS_ALLOC_FAILED: memory exhausted
            raise
        st["alloc_retries"] = st.get("alloc_retries", 0) + 1
        for k in [k for k in cache if k == key or k == (key, "f64")]:
            gpu_eig.close_cache({k: cache.pop(k)})
        st["evictions"] = st.get("evictions", 0) + gs.evict(everything=True)
        gs.torch.cuda.empty_cache()
        free0 = torch_free(gs)
        eig = gpu_eig.eig_bk32(geo, gs.cfg.k_eig, **kw)
    if fresh:                                   # bytes of the new factorization: free memory before and after
        sizes[key] = max(0, free0 - torch_free(gs))
    gs.touch(key)
    st["cache_gib"] = sum(sizes.values()) / 2 ** 30
    st.setdefault("res_max_by_label", {})
    st["res_max_by_label"][label] = max(st["res_max_by_label"].get(label, 0.0), float(es.get("res_s", 0.0)))
    G._sync()
    t2 = time.perf_counter()
    arrs = GV.pack(geo, eig, [Vn[b] for b in range(len(X))])
    t3 = time.perf_counter()
    st["t_geom"] += t1 - t0
    st["t_eig"] += t2 - t1
    st["t_pack"] += t3 - t2
    st["t_factor"] += es.get("factor_s", 0.0)
    st["analyses"] += int(bool(es.get("analysis")))
    st["fallback_fp64"] = st.get("fallback_fp64", 0) + int("fallback_res" in es)
    for k in ("solve_s", "orth_s", "rr_s", "eigh_cpu_s"):
        st[f"t_eig_{k[:-2]}"] = st.get(f"t_eig_{k[:-2]}", 0.0) + es.get(k, 0.0)
    area = (A * float(gs.cfg.mm_factor[d]) ** 2).cpu().numpy()
    if st.get("keep_unit_verts"):        # check (experiments/gpu_pipeline/check_gpu_views.py): the area-1 mesh of the view
        for b, a in enumerate(arrs):     # (key outside views.FIELDS: ring.write ignores it)
            a["unit_verts"] = Vn[b].cpu().numpy()
    return [(a, float(ar)) for a, ar in zip(arrs, area)]


# --- parent ----------------------------------------------------------------------------------------------

class RateCtl:
    """Adaptive views/s cap on the trainer step (``(x s/passo)`` every --log-every steps in its log). For each
    decision one row after the change is dropped and the median of the next two is taken (``m``).
    It goes down ONLY if the last rise worsened the step (m > previous step x (1 + tol)): it goes back to the previous cap
    and keeps it as a ceiling for 10 decisions. A step that worsens WITHOUT a rise before it (the trainer waiting for
    data, a more loaded node) does not make it go down: before (22 October, v100_hyb S on <host>) this triggered a spiral,
    fewer views -> slower trainer -> lower cap, down to 1.5 views/s with 58% data wait. Otherwise,
    if the producer keeps up with the cap (>= 90%: the GPU is not saturated), it rises: x1.5 if the step improved, x1.15 if not.
    Memory errors (cuDSS "status 2", OOM) -> x0.8 immediately. One controller per process."""

    SKIP, WIN = 1, 2       # trainer rows every 50 steps: one decision every ~150 steps

    def __init__(self, cfg) -> None:
        self.path, self.tol = Path(cfg.auto_rate), float(cfg.rate_tol)
        self.lo, self.hi = float(cfg.rate_min), float(cfg.rate_max)
        self.rate = float(cfg.max_rate) if cfg.max_rate > 0 else 8.0
        self.pos, self.vals, self.recent = None, [], []
        self.t_change, self.v_change, self.fail = time.time(), 0, 0
        self.last_check = 0.0
        self.history: list = []

    def _new_steps(self) -> list:
        """The s/step values written in the trainer log since the last read (position in the file; the first round is skipped)."""
        import re
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, 2)
                end = fh.tell()
                if self.pos is None or end < self.pos:      # first round, or new log (resume): from here on
                    self.pos = end
                    return []
                fh.seek(self.pos)
                txt = fh.read(end - self.pos).decode(errors="replace")
        except OSError:
            return []
        cut = txt.rfind("\n") + 1                             # only complete lines
        self.pos += len(txt[:cut].encode())
        # only the lines "passo N: ... (x s/passo)" (the end-of-epoch lines repeat the mean)
        return [float(m) for m in re.findall(r"passo \d+:[^\n]*\(([\d.]+) s/passo\)", txt[:cut])]

    def _set(self, rate: float, why: str, st: dict) -> None:
        self.rate = min(self.hi, max(self.lo, rate))
        self.t_change, self.v_change, self.vals = time.time(), st["views"], []
        self.history.append((round(time.time()), round(self.rate, 2), why))
        st["rate_history"] = self.history[-50:]
        print(f"[gpu_producer] rate {self.rate:.1f} views/s ({why})", flush=True)

    def update(self, st: dict) -> None:
        lf = str(st.get("last_failure", ""))
        if st.get("failures", 0) > self.fail and ("status 2" in lf or "out of memory" in lf.lower()):
            self.fail = st["failures"]
            self._set(self.rate * 0.8, "memory", st)
            return
        self.fail = st.get("failures", 0)
        if time.time() - self.last_check < 20:
            return
        self.last_check = time.time()
        self.vals += self._new_steps()
        if len(self.vals) < self.SKIP + self.WIN:
            return
        m = sorted(self.vals[self.SKIP:])[len(self.vals[self.SKIP:]) // 2]
        achieved = (st["views"] - self.v_change) / max(time.time() - self.t_change, 1e-9)
        prev = self.recent[-1] if self.recent else None
        self.recent = (self.recent + [m])[-5:]
        self.ceil_n = max(0, getattr(self, "ceil_n", 0) - 1)
        st["rate_ctl"] = {"rate": self.rate, "s_per_step": m, "prev": prev, "achieved": achieved}
        last_up = self.history and self.history[-1][2].startswith("su")
        if last_up and prev is not None and m > prev * (1 + self.tol):
            # the rise slowed the trainer down: go back and keep the ceiling
            back = self.rate / getattr(self, "last_up_factor", 1.15)
            self.ceil, self.ceil_n = back, 10
            self._set(back, f"down: step {m:.3f} s > {prev:.3f} x {1 + self.tol:g} after the rise", st)
        elif achieved >= 0.9 * self.rate and not (self.ceil_n and self.rate >= getattr(self, "ceil", 0) - 1e-9):
            up = 1.5 if prev is not None and m < prev * (1 - self.tol) else 1.15
            if self.ceil_n:
                up = min(up, max(1.0, self.ceil / self.rate))
            self.last_up_factor = up
            self._set(self.rate * up, f"up x{up:.2f}: step {m:.3f} s, produced {achieved:.1f}/s", st)
        else:
            self.vals = []                      # GPU saturated or below the ceiling: stay here and re-measure

STAT_KEYS = ("views", "verts", "failures", "analyses", "fallback_fp64", "batch_retries", "alloc_retries", "evictions", "t_geom", "t_eig", "t_pack", "t_factor",
             "t_eig_solve", "t_eig_orth", "t_eig_rr", "t_eig_eigh_cpu")


def new_stats() -> dict:
    return {**{k: 0 for k in STAT_KEYS}, "by_label": {}, "by_domain": {}}


def merge_stats(st: dict, stl: dict) -> None:
    for k in STAT_KEYS:
        st[k] = st.get(k, 0) + stl.get(k, 0)
    for k in ("by_label", "by_domain"):
        for a, b in stl[k].items():
            st[k][a] = st[k].get(a, 0) + b
    for a, b in stl.get("res_max_by_label", {}).items():
        st.setdefault("res_max_by_label", {})[a] = max(st.get("res_max_by_label", {}).get(a, 0.0), b)
    if "cache_gib" in stl:
        st["cache_gib"] = stl["cache_gib"]
    if stl.get("last_failure"):
        st["last_failure"] = stl["last_failure"]

def main() -> None:
    cfg = build_parser().parse_args()
    if cfg.label_draw != "perm":
        print("[gpu_producer] --label-draw replace: per-discretization batches of variable size (more cuDSS "
              "analyses); the massive run uses perm", flush=True)
    t_load = time.time()
    domains, uni, srcs, tg = setup(cfg)
    import mesh_ops as mo  # noqa: F401  (views put v2_work/genict on sys.path)
    rg0 = np.random.default_rng(np.random.SeedSequence([cfg.seed, 99_001]))
    base_F = {}
    for d in domains:           # base topology: prepare_open_surface of a neutral view
        src = srcs[d]
        V, F, _ = src.view_mesh(src.identity(rg0), rg0, False)
        base_F[d] = np.ascontiguousarray(_work_mesh(src, V, F)[1], dtype=np.int32)
    for d in (k for k in srcs if k not in domains):      # pseudo-domains A>B (--xtemplate)
        src = srcs[d]
        V, F, _ = src.view_mesh(src.identity(rg0), rg0, False)
        base_F[d] = np.ascontiguousarray(_work_mesh(src, V, F)[1], dtype=np.int32)
    _W.update(cfg=cfg, srcs=srcs, uni=uni, tg=tg, base_F=base_F)
    dev_i = int(cfg.device.split(":")[-1]) if ":" in cfg.device else 0
    print(f"[gpu_producer] {cfg.device}: sources in {time.time() - t_load:.0f}s, domains {domains} p={cfg.probs}, "
          f"{cfg.cpu_workers} CPU processes, {cfg.ids_per_round} identities per round, pool {cfg.pool_size} entries per "
          f"(domain, discretization), refresh every {cfg.pool_refresh} rounds", flush=True)
    ctx = mp.get_context("fork")
    pool = ctx.Pool(cfg.cpu_workers)            # before CUDA
    import torch
    import gpu_views as GV
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(cfg.device)
    torch.cuda.set_device(dev)
    if cfg.cache_gib <= 0:
        cfg.cache_gib = 0.35 * torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    gs = GPUState(cfg, list(base_F), base_F, dev)
    pseed = [cfg.seed, 50_000 + 100 * dev_i + cfg.producer_index]
    n_entry = 0
    t0 = time.time()
    tasks = []
    # only the discretizations with weight > 0 (e.g. crop=0 in the scale pilot)
    pooled = [lab for lab in GV.POOLED if cfg.label_p[cfg.labels.index(lab)] > 0]
    for d in base_F:
        for lab in pooled:
            for _ in range(cfg.pool_size):
                tasks.append((d, lab, (*pseed, 1, n_entry)))
                n_entry += 1
    for e in pool.imap_unordered(_entry, tasks):
        gs.add_entry(e)
    errs = [e["err"] for d in base_F for lab in pooled for e in gs.pool[d][lab]]
    print(f"[gpu_producer] pool: {len(tasks)} entries in {time.time() - t0:.0f}s, maximum deviation of the correspondence "
          f"{max(errs):.2e} (fraction of the diagonal)", flush=True)

    ring = Ring(cfg.ring, int(cfg.ring_gb * 2 ** 30), cfg.evict_every, cfg.evict_by_count)
    sdir = Path(cfg.stats_dir) if cfg.stats_dir else ring.root / "stats"
    sdir.mkdir(parents=True, exist_ok=True)
    stats_path = sdir / f"g{dev_i:03d}_{cfg.producer_index:02d}.json"
    st = {"device": cfg.device, "pid": os.getpid(), "t_start": time.time(), **new_stats(), "groups": 0, "shards": 0,
          "bytes": 0, "rounds": 0, "pool_refreshed": 0, "t_first_shard": None, "views_at_first_shard": 0,
          "t_wait_cpu": 0.0, "t_write": 0.0, "t_cpu": 0.0}
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    rng = np.random.default_rng(np.random.SeedSequence([*pseed, 2]))
    doms = list(cfg.probs)
    p = np.asarray([cfg.probs[d] for d in doms])
    n_group = 0

    cur = {"d": None, "left": 0}

    def submit():
        nonlocal n_group
        if cur["left"] <= 0:
            cur["d"], cur["left"] = doms[int(rng.choice(len(doms), p=p))], max(1, cfg.domain_block)
        cur["left"] -= 1
        d = cur["d"]
        ts = []
        for _ in range(cfg.ids_per_round):
            seed = (cfg.seed, 10_000 + 100 * dev_i + cfg.producer_index, n_group)
            ts.append((d, f"{d}/{cfg.seed}-g{dev_i}.{cfg.producer_index}-{n_group}", seed))
            n_group += 1
        return d, pool.map_async(_group, ts)

    inflight = [submit() for _ in range(max(1, cfg.prefetch_rounds))]
    refresh = None
    stop_at = time.time() + cfg.duration if cfg.duration > 0 else 0.0
    last_print, last_dump, last_v = time.time(), 0.0, 0
    tls = threading.local()

    def work(d, groups, ridx):
        """A GPU round in a thread, with its own stream and its own statistics (summed by the parent)."""
        if not hasattr(tls, "stream"):
            tls.stream = torch.cuda.Stream(device=dev)
        stl = new_stats()
        with torch.cuda.stream(tls.stream):
            out = round_views(gs, d, groups, np.random.default_rng(np.random.SeedSequence([*pseed, 3, ridx])), stl)
            tls.stream.synchronize()
        return out, stl

    gpu_ex = ThreadPoolExecutor(max_workers=max(1, cfg.gpu_workers))
    bucket = {"t": time.time()}
    ctl = RateCtl(cfg) if cfg.auto_rate else None
    gq: deque = deque()
    ridx = 0
    try:
        while not stop["flag"] and (not stop_at or time.time() < stop_at):
            while len(gq) < max(1, cfg.gpu_workers):
                d, fut = inflight.pop(0)
                t = time.perf_counter()
                groups = fut.get()
                st["t_wait_cpu"] += time.perf_counter() - t
                inflight.append(submit())
                st["t_cpu"] += sum(g["t_cpu"] for g in groups)
                gq.append(gpu_ex.submit(work, d, groups, ridx))
                ridx += 1
            done, stl = gq.popleft().result()
            merge_stats(st, stl)
            torch.cuda.empty_cache()           # the memory of the rounds goes back to the trainer (the cuDSS cache stays)
            if ctl is not None:                # adaptive rate: reads the trainer step and moves the cap
                ctl.update(st)
            rate = ctl.rate if ctl is not None else cfg.max_rate
            if rate > 0:                       # token-bucket views/s cap: no bursts beyond 10 s of credit
                now = time.time()
                bucket["t"] = max(bucket["t"], now - 10.0) + sum(len(g["views"]) for g in done) / rate
                if bucket["t"] > now:
                    time.sleep(min(bucket["t"] - now, 30.0))
                    st["t_throttle"] = st.get("t_throttle", 0.0) + min(bucket["t"] - now, 30.0)
            st["rounds"] += 1
            t = time.perf_counter()
            for j in range(0, len(done), cfg.groups_per_shard):
                _, nb = ring.write(done[j:j + cfg.groups_per_shard], 1000 + dev_i, cfg.recipe if cfg.provenance else None)
                st["shards"] += 1
                st["bytes"] += nb
            st["groups"] += len(done)
            st["t_write"] += time.perf_counter() - t
            if st["t_first_shard"] is None and st["shards"]:
                st["t_first_shard"], st["views_at_first_shard"] = time.time(), st["views"]
            # rotating pool: a new entry (CPU, asynchronous) in place of a random one of the same (domain, label)
            if refresh is not None and refresh[1].ready():
                (dd, lab, slot), r = refresh
                try:
                    gs.add_entry(r.get(), replace=slot)
                    st["pool_refreshed"] += 1
                except Exception as exc:  # noqa: BLE001
                    st["pool_refresh_failures"] = st.get("pool_refresh_failures", 0) + 1
                    st["last_failure"] = f"pool {dd}/{lab}: {type(exc).__name__}: {exc}"[:300]
                refresh = None
            if refresh is None and cfg.pool_refresh and st["rounds"] % cfg.pool_refresh == 0:
                rdoms = doms + [k for k in base_F if k not in doms]      # also the pseudo-domains A>B (--xtemplate)
                dd, lab = rdoms[int(rng.integers(len(rdoms)))], pooled[int(rng.integers(len(pooled)))]
                slot = int(rng.integers(cfg.pool_size))
                refresh = ((dd, lab, slot), pool.apply_async(_entry, ((dd, lab, (*pseed, 1, n_entry)),)))
                n_entry += 1
            now = time.time()
            if now - last_dump > cfg.stats_every / 2:
                st["gpu_mem_used_gib"] = (torch.cuda.mem_get_info(dev)[1] - torch.cuda.mem_get_info(dev)[0]) / 2 ** 30
                st["torch_reserved_gib"] = torch.cuda.memory_reserved(dev) / 2 ** 30
                P._dump(stats_path, st)
                last_dump = now
            if now - last_print >= cfg.stats_every:
                rate = (st["views"] - last_v) / (now - last_print)
                print(f"[gpu_producer] {now - st['t_start']:6.0f}s views {st['views']} ({rate:.1f}/s) rounds {st['rounds']} "
                      f"failed {st['failures']} analyses {st['analyses']} | per view: geometry "
                      f"{st['t_geom'] / max(st['views'], 1) * 1e3:.1f} ms, eigenvectors {st['t_eig'] / max(st['views'], 1) * 1e3:.1f} ms, "
                      f"packing {st['t_pack'] / max(st['views'], 1) * 1e3:.1f} ms, writing "
                      f"{st['t_write'] / max(st['views'], 1) * 1e3:.1f} ms, CPU wait {st['t_wait_cpu']:.0f}s", flush=True)
                last_print, last_v = now, st["views"]
    finally:
        gpu_ex.shutdown(wait=False, cancel_futures=True)
        st["t_end"] = time.time()
        P._dump(stats_path, st)
        pool.terminate()
        el = st["t_end"] - st["t_start"]
        ss = (st["views"] - st["views_at_first_shard"]) / max(st["t_end"] - (st["t_first_shard"] or st["t_end"]), 1e-9)
        summ = {**{k: v for k, v in st.items() if not isinstance(v, dict)}, "by_label": st["by_label"],
                "by_domain": st["by_domain"], "res_max_by_label": st.get("res_max_by_label", {}), "elapsed_s": el, "views_per_s_wall": st["views"] / max(el, 1e-9),
                "views_per_s_steady": ss, "gpu_s_per_view": {k: st.get(f"t_{k}", 0.0) / max(st["views"], 1)
                                                             for k in ("geom", "eig", "pack", "write", "factor", "eig_solve",
                                                                       "eig_orth", "eig_rr", "eig_eigh_cpu")},
                "cpu_s_per_view": st["t_cpu"] / max(st["views"], 1)}
        print("[gpu_producer] summary " + json.dumps(summ), flush=True)
        if cfg.summary:
            Path(cfg.summary).parent.mkdir(parents=True, exist_ok=True)
            Path(cfg.summary).write_text(json.dumps(summ, indent=1) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CPU producers of the P1 pipeline: fresh views, operators and shards in the ring buffer.

    experiments/run.sh v3_work/stream/producer.py --ring /tmp/$SLURM_JOB_ID/stream --ring-gb 40 --n-proc 96 \
        [--k-eig 64|128] [--alpha 0] [--domains bfm2019,ict,gnm,flame2020,famos] [--duration 0]

Each process (fork of the parent, which loads models and bases once: the pages stay shared) repeats:
  1. domain d ~ p_d proportional to n_d^alpha (``sources.domain_probs``; alpha 0 = uniform);
  2. a fresh identity (3DMM: wide-tailed coefficients; FaMoS: a TRAIN person) and its s_i from the
     neutral shape (unified GT);
  3. ``--views`` views: expression with probability ``--p-expr`` per view, or an explicit share per group
     (``--expr-frac``, also per domain) (model prior; FaMoS: a registered frame), discretization
     drawn with the ``--label-weights`` weights (up60k at low frequency) or, with ``--label-draw perm``, without replacement
     within the group like C3M, operators with ``--k-eig`` eigenvectors (views.make_view);
     with ``--canonical-gt`` also the targets of the E12 GT from the neutral shape (targets.py: FR, SR, S_i) and
     the area in true mm^2 of each view (global input);
  4. ``--groups-per-shard`` identities in one shard, written in the ring (ring.Ring, FIFO at ``--ring-gb``).
All the random numbers of a process come from SeedSequence([seed, process]).

Massive run (slurm/massive.sbatch, slurm/extra_producers.sbatch):
  * ``--sources massive|open_core|<domains>``: source presets (sources.SOURCE_PRESETS; FLAME 2023 Open, not 2020);
  * ``--provenance``: one generator per group, SeedSequence([seed, process, group]), and in the shard seed, sources,
    inherited license, coefficients, recipe: regen.py regenerates every view; code version in the recipe from
    FORMA_CODE_VERSION (the frozen copy of massive.sbatch) or, without it, from git;
  * ``--mm-aug hybrid=..,expr_transfer=..,rbf=..``: groups of the v3_work/mm_aug multipliers (aug_group_spec:
    ONE hybrid / bumped / pure identity with the expression transfer, and its views), GT from the exact neutral;
  * ``--stats-dir`` for a ring shared by several jobs, ``--evict-every`` for a ring on shared storage.
Secondary run (ablation, slurm/secondary_partial_a100.sbatch): ``--partial-p p [--partial-area lo,hi]``, variable
per-view partiality (partial_aug.py: band from the border, planar cut, holes; seed from the view's noise seed,
no draw from the group's generator). Off (p = 0, default) the ring and the recipe are those of before.
Subdivision (2x2 ablation, amendment 1): ``--subdiv flame2023=1``, the views of those 3DMMs subdivided 1-to-4 with the
midpoints before the discretization (sources.MMSource.upsample, like the FLAME sets of D1); no extra draw,
``subdiv`` in the recipe (regen.py honours it). Empty (default) ring and recipe are those of before.
Expression amplitude (scale pilot, experiments/scaling_pilot): ``--expr-scale f``, expression coefficients of the 3DMMs
x f (sources.MMSource.scale_expression), ``expr_scale`` in the recipe (regen.py honours it); 1 (default) = as before.
Model to be released (design notes (not included)): ``--release`` admits the test and development 3DMMs (sources.RELEASE_ONLY:
HIFI3D, FaceVerse, FaceScape) and puts FaMoS on the FLAME 2023 Open template; ``--famos-exclude`` removes the
held-out persons of the monitoring (experiments/massive/heldout.json). ``release`` and ``famos_exclude`` in the recipe (regen.py
honours them); without ``--release`` ring and recipe are those of before.
Cross-template views (STREAM_XTEMPLATE): ``--xtemplate p``, each view of a GNM, ICT or FLAME 2023 group with
probability p made from the same identity remapped onto another open template of the sources BEFORE the discretization
(xtemplate.py: barycentric map between templates, label ``<discretization>@<B>``, same GT); ``--xtemplate-mode
extent`` = extent-only control. ``xtemplate`` in the recipe (regen.py honours it). 0 (default) = ring and recipe
of before.

Statistics: ``<ring>/stats/w<NNN>.json`` per process (views, groups, bytes, seconds per phase, failures) and,
from the parent, a line every ``--stats-every`` s with views/s in the interval, shards and GiB in the ring;
``--summary`` writes the final summary in JSON (steady state = after the first shard of each process).

BLAS threads at 1 per process (set here, before numpy): the parallelization is per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import sources as S  # noqa: E402
import xtemplate as XT  # noqa: E402
from ring import Ring  # noqa: E402


def parse_weights(txt: str, keys) -> dict:
    out = {}
    for item in txt.split(","):
        k, v = item.split("=")
        if k not in keys:
            raise SystemExit(f"{k!r} not in {keys}")
        out[k] = float(v)
    return out


def build_parser() -> argparse.ArgumentParser:
    import views as VW
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ring", required=True, help="ring directory (on /tmp: counts against --mem)")
    p.add_argument("--ring-gb", type=float, default=32.0, help="ring budget in GiB (FIFO)")
    p.add_argument("--evict-every", type=int, default=1,
                   help="budget applied every N writes of the process (ring shared on shared storage: e.g. 8)")
    p.add_argument("--evict-by-count", action="store_true",
                   help="budget as a number of shards (mean size), counted by names only: for the shared ring")
    p.add_argument("--n-proc", type=int, default=8)
    p.add_argument("--k-eig", type=int, default=128, choices=[64, 128])
    p.add_argument("--evecs-dtype", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--domains", default=",".join(S.DOMAINS))
    p.add_argument("--sources", default="", help="sources, replaces --domains: preset (massive = bfm2019, ict, gnm, "
                                                 "flame2023, famos; open_core = gnm, ict, flame2023) or domains")
    p.add_argument("--provenance", action="store_true",
                   help="one seed per group, SeedSequence([seed, process, group]): every view is regenerable "
                        "(regen.py); the group carries seed, inherited license, coefficients and the recipe")
    p.add_argument("--alpha", type=float, default=0.0, help="p_d ~ n_d^alpha (0 = uniform across domains)")
    p.add_argument("--domain-sizes", default="", help="n_d, e.g. 'famos=80,ict=100' (default: modes / persons)")
    p.add_argument("--views", type=int, default=4, help="views per identity")
    p.add_argument("--groups-per-shard", type=int, default=2)
    p.add_argument("--p-expr", type=float, default=0.6)
    p.add_argument("--expr-frac", default="-1",
                   help="explicit share: in each group exactly round(f * views) views with expression (stochastic "
                        "rounding), the others neutral; < 0 = --p-expr per view. Per domain: 'bfm2019=0,ict=0.2315,"
                        "gnm=0.1968' (the C3M shares; all the domains of the sources)")
    p.add_argument("--expr-scale", type=float, default=1.0,
                   help="amplitude of the 3DMM expressions: pca = sigma of the coefficients x f, blendshape x f truncated "
                        "at 1 (sources.MMSource.scale_expression; 1 = the model prior, the default)")
    p.add_argument("--canonical-gt", action="store_true",
                   help="targets of the E12 GT per group (fr, sr, S: targets.py) and area_mm2 per view (global input)")
    p.add_argument("--mm-aug", default="",
                   help="multipliers of v3_work/mm_aug, per-group probability for the 3DMMs, e.g. "
                        "'hybrid=0.3,expr_transfer=0.15,rbf=0.15' (the rest: pure identities; FaMoS always pure)")
    p.add_argument("--mm-aug-validate", default="cheap", choices=["none", "cheap", "full"],
                   help="validity checks of mm_aug (cheap: flipped and degenerate triangles, 0.05 s per view)")
    p.add_argument("--v-max", type=int, default=S.V_MAX, help="native patches beyond V_MAX vertices -> decimated topology")
    p.add_argument("--v-work", type=int, default=S.V_WORK, help="vertices of the decimated working topology")
    p.add_argument("--label-weights", default=",".join(f"{k}={v:g}" for k, v in VW.LABEL_WEIGHTS.items()))
    p.add_argument("--label-draw", default="replace", choices=["replace", "perm"],
                   help="replace: discretization of each view drawn with the --label-weights weights, with replacement; "
                        "perm: without replacement within the group, uniform among the labels with weight > 0 (C3M, "
                        "_sample_subject_mesh_entries: one view per topology)")
    p.add_argument("--partial-p", type=float, default=0.0,
                   help="per-view probability of the variable partiality (partial_aug.py; 0 = off, the default)")
    p.add_argument("--partial-area", default="",
                   help="lo,hi: area fraction removed by band or planar cut, U(lo, hi) (default of partial_aug: "
                        "0.03,0.40)")
    p.add_argument("--subdiv", default="",
                   help="1-to-4 subdivisions of the views per domain, e.g. 'flame2023=1' (sources.MMSource.upsample; "
                        "empty = none, the default)")
    p.add_argument("--release", action="store_true",
                   help="model to be released: also HIFI3D, FaceVerse, FaceScape (sources.RELEASE_ONLY), FaMoS on FLAME 2023")
    p.add_argument("--famos-exclude", default="", help="FaMoS TRAIN persons out of training (held-out), comma "
                                                       "separated; only with --release")
    p.add_argument("--xtemplate", type=float, default=0.0,
                   help="per-view probability of the cross-template view (xtemplate.py; 0 = off, the default)")
    p.add_argument("--xtemplate-mode", default="remap", choices=["remap", "extent"],
                   help="remap: connectivity of the other template; extent: control, only the crop to its support")
    p.add_argument("--geom-only", action="store_true",
                   help="views without operators (views.geometry: same vertices, faces and mass, k = 0): only for the "
                        "_pure backbones, which do not read them (train_stream.py --stream-geom-only); off by default")
    p.add_argument("--seed", type=int, default=20261009)
    p.add_argument("--duration", type=float, default=0.0, help="seconds (0 = until stopped)")
    p.add_argument("--stats-every", type=float, default=30.0)
    p.add_argument("--summary", default="", help="JSON of the final summary")
    p.add_argument("--stats-dir", default="", help="per-process statistics (default <ring>/stats; a ring shared "
                                                   "by several jobs: one directory per job)")
    p.add_argument("--cpus", default="", help="logical CPUs of the producers, e.g. '8-31,40-63' (empty = all): the others "
                                              "stay with the trainer (contention slows the step down, see README)")
    return p


def cpu_list(txt: str) -> set:
    out: set = set()
    for item in txt.split(","):
        a, _, b = item.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


# --- multipliers (v3_work/mm_aug): hybrids, expression transfer, RBF bumps ---------------------------

MM_AUG_KINDS = ("hybrid", "expr_transfer", "rbf")


def check_mm_aug(txt: str) -> dict:
    """Per-group probabilities of the --mm-aug kinds (the rest: pure identities)."""
    probs = parse_weights(txt, MM_AUG_KINDS)
    if sum(probs.values()) > 1 + 1e-9 or min(probs.values()) < 0:
        raise SystemExit(f"--mm-aug {txt}: probabilities outside [0, 1]")
    return probs


def mm_aug_setup(cfg, domains) -> tuple:
    """(AugLibrary, AugConfig) of v3_work/mm_aug on the producer's sources: templates = the 3DMMs among ``domains``, sources
    of the hybrids = the same, sources of the expressions = the same plus FaMoS if present. No source outside
    ``--sources``: with the open_core preset the hybrids stay in the open core."""
    from v3_work.mm_aug import aug as AG
    tpls = tuple(d for d in domains if d in AG.ALL_TEMPLATES)
    if len(tpls) < 2:
        raise SystemExit(f"--mm-aug: at least two 3DMMs are needed among the sources ({domains})")
    exprs = tpls + (("famos",) if "famos" in domains else ())
    acfg = AG.AugConfig(p_kind=(("pure", 0.0),) + tuple((k, float(v)) for k, v in cfg.mm_aug_probs.items()),
                        templates=tpls, hybrid_sources=tpls, expr_sources=exprs, p_expr=cfg.p_expr,
                        validate=cfg.mm_aug_validate)
    return AG.AugLibrary(acfg), acfg


def group_kind(rg: np.random.Generator, cfg, domain: str) -> str:
    """Kind of the group: pure without --mm-aug (no draw: the generator sequence stays that of before) and
    for FaMoS; otherwise one draw with the --mm-aug probabilities."""
    probs = getattr(cfg, "mm_aug_probs", None)
    if not probs or domain == "famos":
        return "pure"
    u, acc = rg.random(), 0.0
    for k in MM_AUG_KINDS:
        acc += probs.get(k, 0.0)
        if u < acc:
            return k
    return "pure"


def aug_group_spec(lib, acfg, A: str, kind: str, rg: np.random.Generator, cfg) -> dict:
    """A group of the multipliers on template A: ONE identity (hybrid, bumped or pure for the transfer) and its
    ``cfg.views`` views (native expression of A, or transferred from another source for expr_transfer, with the share
    of --expr-frac/--p-expr), with the validity checks of mm_aug (``--mm-aug-validate``): a rejected identity
    is redrawn up to max_tries times and then becomes pure, a rejected expression is redrawn and then the view stays
    neutral. Everything from the group's generator: used by make_aug_group and regen.py."""
    from v3_work.mm_aug import aug as AG
    check = acfg.validate
    for attempt in range(acfg.max_tries + 1):
        k = kind if attempt < acfg.max_tries else "pure"
        ident = AG.draw_identity(rg, "pure" if k == "expr_transfer" else k, A, acfg, lib)
        spec0 = AG.assemble({"identity": ident, "expression": None, "kind": k}, lib, check=check)
        if check == "none" or AG.valid(spec0, lib) or attempt == acfg.max_tries:
            break
    quota = expr_quota(rg, cfg, A)
    labels = group_labels(rg, cfg)
    views, sources = [], [A] + ([ident["B"]] if ident.get("B") else [])
    for i in range(cfg.views):
        want = quota[i] if quota is not None else bool(rg.random() < cfg.p_expr)
        spec, expr = spec0, None
        if want:
            mode = "transfer" if k == "expr_transfer" else "native"
            for _ in range(acfg.max_tries):
                e = AG.draw_expression(rg, A, mode, acfg, lib)
                sp = AG.assemble({"identity": ident, "expression": e, "kind": k}, lib, check=check)
                if check == "none" or AG.valid(sp, lib):
                    spec, expr = sp, e
                    break
        if expr is not None and expr["source"] not in sources:
            sources.append(expr["source"])
        label = labels[i] if labels is not None else cfg.labels[int(rg.choice(len(cfg.labels), p=cfg.label_p))]
        views.append({"i": i, "V": spec["V"], "F": spec["F"], "tag": "expr" if expr else "neutral", "label": label,
                      "noise_seed": int(rg.integers(2 ** 31)), "expression": expr})
    return {"kind": k, "kind_drawn": kind, "attempt": attempt, "identity": ident, "P": spec0["neutral_points"],
            "views": views, "sources": sources}


def make_aug_group(lib, acfg, domain: str, kind: str, rg: np.random.Generator, cfg, uni: S.Unified, key: str,
                   st: dict, tg=None, seed=None) -> dict:
    """make_group for the multiplier groups: GT (s_i and, with --canonical-gt, FR/SR/S_i) from the EXACT neutral
    of the sample on the unified region (mm_aug), views and operators like the pure ones."""
    import views as VW
    t0 = time.perf_counter()
    G = aug_group_spec(lib, acfg, domain, kind, rg, cfg)
    s = uni.svec(G["P"])
    extra, area_factor = {}, None
    if tg is not None:
        t = tg(domain, G["P"])
        extra = {"fr": t["fr"], "sr": t["sr"], "S": float(t["S"])}
        area_factor = cfg.mm_factor[domain]
    st["t_ident"] += time.perf_counter() - t0
    out = []
    for v in G["views"]:
        try:
            arr, meta = VW.make_view(v["V"], v["F"], v["label"], cfg.k_eig, cfg.evecs_dtype, v["noise_seed"],
                                     area_factor=area_factor, partial=getattr(cfg, "partial", None),
                                     geom_only=getattr(cfg, "geom_only", False))
        except Exception as exc:  # noqa: BLE001
            st["failures"] += 1
            st["last_failure"] = f"{domain}/{G['kind']}/{v['label']}: {type(exc).__name__}: {exc}"
            continue
        meta["expr"] = v["tag"]
        if seed is not None:
            meta.update(vi=v["i"], noise_seed=v["noise_seed"], frame=int((v["expression"] or {}).get("frame", -1)))
        for ph in ("gen", "ops", "pack"):
            st[f"t_{ph}"] += meta.pop(f"t_{ph}")
        st["views"] += 1
        count_partial(st, meta)
        st["by_label"][v["label"]] = st["by_label"].get(v["label"], 0) + 1
        st["verts"] += meta["n"]
        out.append((arr, meta))
    st["by_domain"][domain] = st["by_domain"].get(domain, 0) + len(out)
    st["by_origin"] = st.get("by_origin", {})
    st["by_origin"][G["kind"]] = st["by_origin"].get(G["kind"], 0) + len(out)
    count_expr(st, domain, out)
    g = {"key": key, "domain": domain, "s": s, "views": out, "origin": G["kind"], **extra}
    if seed is not None:
        lic, rank = S.inherited_license(G["sources"])
        g["prov"] = {"seed": [int(x) for x in seed], "sources": G["sources"], "license": lic, "license_rank": rank,
                     "person": None, "kind_drawn": G["kind_drawn"], "attempt": G["attempt"],
                     "mm_aug": {"identity": G["identity"], "expressions": [v["expression"] for v in G["views"]]}}
        g["zid"] = np.asarray(G["identity"]["z_A"], dtype=np.float64)
    return g


# --- a group = an identity with its views -----------------------------------------------------------

def count_expr(st: dict, domain: str, out: list) -> None:
    """Views with expression, in total and per domain (share measured against --expr-frac)."""
    n = sum(m["expr"] == "expr" for _, m in out)
    st["expr_views"] = st.get("expr_views", 0) + n
    st["expr_by_domain"] = st.get("expr_by_domain", {})
    st["expr_by_domain"][domain] = st["expr_by_domain"].get(domain, 0) + n


def count_partial(st: dict, meta: dict) -> None:
    """Partial views, fallbacks to the whole view and sum of the area losses (only with --partial-p)."""
    pi = meta.get("partial")
    if pi is None:
        return
    st["partial_views"] = st.get("partial_views", 0) + int(pi["on"])
    st["partial_fallback"] = st.get("partial_fallback", 0) + int(bool(pi.get("fallback")))
    st["partial_loss_sum"] = st.get("partial_loss_sum", 0.0) + float(pi.get("loss", 0.0))
    st["partial_by_mode"] = st.get("partial_by_mode", {})
    if pi["on"]:
        st["partial_by_mode"][pi["mode"]] = st["partial_by_mode"].get(pi["mode"], 0) + 1


def parse_expr_frac(txt: str, domains) -> float | dict:
    """--expr-frac: a number (all domains) or 'domain=f,...' with ALL the domains of the sources."""
    if "=" not in str(txt):
        return float(txt)
    out = parse_weights(txt, list(domains))
    if set(out) != set(domains):
        raise SystemExit(f"--expr-frac {txt}: missing {sorted(set(domains) - set(out))}")
    return out


def expr_frac_of(cfg, domain: str) -> float:
    f = cfg.expr_frac
    return float(f[domain]) if isinstance(f, dict) else float(f)


def expr_quota(rng: np.random.Generator, cfg, domain: str = "") -> list[bool] | None:
    """Explicit share (--expr-frac, of the domain if given per domain): which views of the group have the expression;
    None = Bernoulli(--p-expr) per view, drawn in the view loop as before (same generator sequence)."""
    f = expr_frac_of(cfg, domain)
    if f < 0:
        return None
    x = f * cfg.views
    n = int(np.floor(x)) + int(rng.random() < x - np.floor(x))
    on = np.zeros(cfg.views, dtype=bool)
    on[rng.permutation(cfg.views)[:n]] = True
    return on.tolist()


def group_labels(rng: np.random.Generator, cfg) -> list[str] | None:
    """--label-draw perm: the discretizations of the group without replacement, uniform among the labels with weight > 0,
    like _sample_subject_mesh_entries of C3M (robustness/train_runner.py: one mesh per topology, topologies in
    random order); beyond the number of labels it restarts with a new permutation. None = --label-draw
    replace: one draw with the weights per view, in the view loop as before (same sequence)."""
    if getattr(cfg, "label_draw", "replace") != "perm":
        return None
    labs = [lab for lab, p in zip(cfg.labels, cfg.label_p) if p > 0]
    idx = np.concatenate([rng.permutation(len(labs)) for _ in range(-(-cfg.views // len(labs)))])[:cfg.views]
    return [labs[int(i)] for i in idx]


def view_recipe(src, ident, rng: np.random.Generator, cfg, domain: str = ""):
    """The views of a group before the discretization, in the order in which they consume the generator:
    (index, V, F, expression label, discretization, noise seed, FaMoS frame or -1).
    Used by make_group and regen.py: same sequence, same mesh."""
    quota = expr_quota(rng, cfg, domain)
    labels = group_labels(rng, cfg)
    for i in range(cfg.views):
        V, F, tag = src.view_mesh(ident, rng, quota[i] if quota is not None else bool(rng.random() < cfg.p_expr))
        label = labels[i] if labels is not None else cfg.labels[int(rng.choice(len(cfg.labels), p=cfg.label_p))]
        yield i, V, F, tag, label, int(rng.integers(2 ** 31)), int(getattr(src, "last_frame", -1))


def recipe(cfg, acfg=None) -> dict:
    """The parameters needed to regenerate a group from its seed (regen.py), written in every shard; ``partial``
    only with --partial-p (without it, the recipe is that of before key by key)."""
    out = {"views": cfg.views, "p_expr": cfg.p_expr, "expr_frac": cfg.expr_frac, "labels": list(cfg.labels),
           "label_p": [float(x) for x in cfg.label_p], "label_draw": cfg.label_draw, "v_max": cfg.v_max, "v_work": cfg.v_work,
           "code": getattr(cfg, "code_version", ""), "mm_aug_probs": dict(getattr(cfg, "mm_aug_probs", {}) or {}),
           "mm_aug_config": acfg.to_dict() if acfg is not None else None}
    if getattr(cfg, "partial", None) is not None:
        out["partial"] = dict(cfg.partial)
    if getattr(cfg, "subdiv", None):
        out["subdiv"] = dict(cfg.subdiv)
    if getattr(cfg, "expr_scale", 1.0) != 1.0:
        out["expr_scale"] = float(cfg.expr_scale)
    if getattr(cfg, "release", False):
        out["release"] = True
        out["famos_exclude"] = list(cfg.famos_exclude_list)
    if getattr(cfg, "xtemplate", 0.0) > 0:
        out["xtemplate"] = dict(cfg.xt_recipe)
    if getattr(cfg, "geom_only", False):     # views without operators (the geometry is the usual one)
        out["geom_only"] = True
    return out


def make_group(src, domain: str, rng: np.random.Generator, cfg, uni: S.Unified, key: str, st: dict,
               tg=None, seed=None) -> dict:
    import views as VW
    t0 = time.perf_counter()
    ident = src.identity(rng)
    P = src.neutral_points(ident)
    s = uni.svec(P)
    if src.kind == "famos":
        key = f"famos/{ident}"
    extra, area_factor = {}, None
    if tg is not None:                 # E12 GT: FR, SR, S_i from the same neutral shape (targets.py)
        t = tg(domain, P)
        extra = {"fr": t["fr"], "sr": t["sr"], "S": float(t["S"])}
        area_factor = cfg.mm_factor[domain]
    st["t_ident"] += time.perf_counter() - t0
    out = []
    xt = XT.draw(getattr(cfg, "xt_recipe", None), seed, cfg.views, domain) if seed is not None else [None] * cfg.views
    t1 = time.perf_counter()
    for i, V, F, tag, label, noise_seed, frame in view_recipe(src, ident, rng, cfg, domain):
        st["t_mesh"] += time.perf_counter() - t1
        try:
            if xt[i]:                 # cross-template view: the base mesh on the connectivity of xt[i], then the discretization
                V, F = XT.apply(domain, xt[i], V, F, cfg.xtemplate_mode)
            arr, meta = VW.make_view(V, F, label, cfg.k_eig, cfg.evecs_dtype, noise_seed, area_factor=area_factor,
                                     partial=getattr(cfg, "partial", None),
                                     geom_only=getattr(cfg, "geom_only", False))
            label = meta["label"] = XT.label_of(label, xt[i])
        except Exception as exc:  # noqa: BLE001  (a broken view does not stop the producer)
            st["failures"] += 1
            st["last_failure"] = f"{domain}/{label}: {type(exc).__name__}: {exc}"
            t1 = time.perf_counter()
            continue
        meta["expr"] = tag
        if seed is not None:          # provenance of the view: index in the recipe, noise seed, frame
            meta.update(vi=i, noise_seed=noise_seed, frame=frame)
        for ph in ("gen", "ops", "pack"):
            st[f"t_{ph}"] += meta.pop(f"t_{ph}")
        st["views"] += 1
        count_partial(st, meta)
        st["by_label"][label] = st["by_label"].get(label, 0) + 1
        st["verts"] += meta["n"]
        out.append((arr, meta))
        t1 = time.perf_counter()
    st["by_domain"][domain] = st["by_domain"].get(domain, 0) + len(out)
    st["by_origin"] = st.get("by_origin", {})
    st["by_origin"]["pure"] = st["by_origin"].get("pure", 0) + len(out)
    count_expr(st, domain, out)
    g = {"key": key, "domain": domain, "s": s, "views": out, "origin": "pure", **extra}
    if seed is not None:
        doms = [domain] + sorted({b for b in xt if b})      # the templates of the cross-template views among the sources
        lic, rank = S.inherited_license(doms)
        g["prov"] = {"seed": [int(x) for x in seed], "sources": doms, "license": lic, "license_rank": rank,
                     "person": ident if src.kind == "famos" else None}
        if src.kind == "mm":
            g["zid"] = np.asarray(ident, dtype=np.float64)
    return g


def worker(wid: int, cfg, srcs: dict, uni: S.Unified, stop_at: float, tg=None, aug=None) -> None:
    import torch
    import views as VW
    torch.set_num_threads(1)
    if cfg.cpus:
        os.sched_setaffinity(0, cpu_list(cfg.cpus))
    VW.install_grad_vec()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, wid]))
    ring = Ring(cfg.ring, int(cfg.ring_gb * 2 ** 30), cfg.evict_every, cfg.evict_by_count)
    doms = list(cfg.probs)
    p = np.asarray([cfg.probs[d] for d in doms])
    st = {"wid": wid, "pid": os.getpid(), "t_start": time.time(), "views": 0, "groups": 0, "shards": 0, "bytes": 0,
          "verts": 0, "failures": 0, "evicted": 0, "by_domain": {}, "by_label": {}, "t_first_shard": None,
          "views_at_first_shard": 0, **{f"t_{k}": 0.0 for k in ("ident", "mesh", "gen", "ops", "pack", "write")}}
    stats_path = stats_dir(cfg, ring) / f"w{wid:03d}.json"
    last_dump, n = 0.0, 0
    try:
        while not stop_at or time.time() < stop_at:
            groups = []
            for _ in range(cfg.groups_per_shard):
                d = doms[int(rng.choice(len(doms), p=p))]
                seed = (cfg.seed, wid, n) if cfg.provenance else None
                rg = np.random.default_rng(np.random.SeedSequence(list(seed))) if seed else rng
                kind = group_kind(rg, cfg, d)
                if kind == "pure":
                    g = make_group(srcs[d], d, rg, cfg, uni, f"{d}/{cfg.seed}-{wid}-{n}", st, tg, seed)
                else:
                    g = make_aug_group(*aug, d, kind, rg, cfg, uni, f"{d}/{cfg.seed}-{wid}-{n}", st, tg, seed)
                n += 1
                if g["views"]:
                    groups.append(g)
            if not groups:
                continue
            t0 = time.perf_counter()
            _, nb = ring.write(groups, wid, cfg.recipe if cfg.provenance else None)
            st["t_write"] += time.perf_counter() - t0
            st["shards"] += 1
            st["groups"] += len(groups)
            st["bytes"] += nb
            if st["t_first_shard"] is None:
                st["t_first_shard"], st["views_at_first_shard"] = time.time(), st["views"]
            if time.time() - last_dump > cfg.stats_every / 2:
                _dump(stats_path, st)
                last_dump = time.time()
    finally:
        st["t_end"] = time.time()
        _dump(stats_path, st)


def stats_dir(cfg, ring: Ring) -> Path:
    return Path(cfg.stats_dir) if getattr(cfg, "stats_dir", "") else ring.root / "stats"


def _dump(path: Path, st: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, path)


# --- parent ---------------------------------------------------------------------------------------------

def read_stats(ring: Ring, cfg=None) -> list[dict]:
    out = []
    for f in sorted(stats_dir(cfg, ring).glob("w*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (json.JSONDecodeError, FileNotFoundError):
            continue
    return out


def summarize(ring: Ring, t0: float, cfg) -> dict:
    st = read_stats(ring, cfg)
    now = time.time()
    views = sum(s["views"] for s in st)
    steady = [s for s in st if s.get("t_first_shard")]
    # steady state: views after the first shard of each process, over the time from the first shard to the end (or to now)
    v_ss = sum(s["views"] - s["views_at_first_shard"] for s in steady)
    t_ss = [(s.get("t_end") or now) - s["t_first_shard"] for s in steady]
    rate_ss = sum((s["views"] - s["views_at_first_shard"]) / max(t, 1e-9) for s, t in zip(steady, t_ss))
    lst = ring.listing()
    phases = {k: sum(s[f"t_{k}"] for s in st) for k in ("ident", "mesh", "gen", "ops", "pack", "write")}
    by_dom, by_lab = {}, {}
    for s in st:
        for k, v in s["by_domain"].items():
            by_dom[k] = by_dom.get(k, 0) + v
        for k, v in s["by_label"].items():
            by_lab[k] = by_lab.get(k, 0) + v
    return {"n_proc": cfg.n_proc, "k_eig": cfg.k_eig, "evecs_dtype": cfg.evecs_dtype, "alpha": cfg.alpha,
            "probs": cfg.probs, "views_per_group": cfg.views, "elapsed_s": now - t0, "views": views,
            "views_per_s_wall": views / max(now - t0, 1e-9), "views_steady": v_ss,
            "views_per_s_steady": rate_ss, "groups": sum(s["groups"] for s in st),
            "shards_written": sum(s["shards"] for s in st), "bytes_written": sum(s["bytes"] for s in st),
            "mean_verts_per_view": sum(s["verts"] for s in st) / max(views, 1),
            "bytes_per_view": sum(s["bytes"] for s in st) / max(views, 1),
            "failures": sum(s["failures"] for s in st),
            "expr_fraction": sum(s.get("expr_views", 0) for s in st) / max(views, 1),
            "expr_fraction_by_domain": {d: sum(s.get("expr_by_domain", {}).get(d, 0) for s in st) / max(n, 1)
                                        for d, n in by_dom.items()},
            "views_by_origin": {k: sum(s.get("by_origin", {}).get(k, 0) for s in st)
                                for k in sorted({k for s in st for k in s.get("by_origin", {})})},
            "mm_aug": cfg.mm_aug_probs,
            "canonical_gt": bool(cfg.canonical_gt), "expr_frac": cfg.expr_frac, "p_expr": cfg.p_expr,
            "label_draw": cfg.label_draw,
            "last_failure": next((s["last_failure"] for s in st if s.get("last_failure")), ""),
            **(partial_summary(st, views) if getattr(cfg, "partial", None) is not None else {}),
            **({"subdiv": dict(cfg.subdiv)} if getattr(cfg, "subdiv", None) else {}),
            "cpu_s_per_view": {k: v / max(views, 1) for k, v in phases.items()},
            "views_by_domain": by_dom, "views_by_label": by_lab,
            "ring": {"shards": len(lst), "gib": sum(b for _, b, _ in lst) / 2 ** 30,
                     "seq_min": lst[0][0] if lst else None, "seq_max": lst[-1][0] if lst else None}}


def partial_summary(st: list, views: int) -> dict:
    """Share of partial views and mean area loss (over the partial ones) in the summary, only with --partial-p."""
    n = sum(s.get("partial_views", 0) for s in st)
    modes: dict = {}
    for s in st:
        for k, v in s.get("partial_by_mode", {}).items():
            modes[k] = modes.get(k, 0) + v
    return {"partial_fraction": n / max(views, 1), "partial_views": n,
            "partial_fallback": sum(s.get("partial_fallback", 0) for s in st),
            "partial_mean_loss": sum(s.get("partial_loss_sum", 0.0) for s in st) / max(n, 1), "partial_by_mode": modes}


def main() -> None:
    import partial_aug
    import views as VW
    cfg = build_parser().parse_args()
    cfg.partial = partial_aug.config(cfg.partial_p, cfg.partial_area)
    cfg.mm_aug_probs = check_mm_aug(cfg.mm_aug) if cfg.mm_aug else {}
    cfg.labels = list(VW.LABELS)
    lw = parse_weights(cfg.label_weights, VW.LABELS)
    w = np.asarray([lw.get(k, 0.0) for k in cfg.labels])
    cfg.label_p = w / w.sum()
    domains = S.parse_sources(cfg.sources) if cfg.sources else [d for d in cfg.domains.split(",") if d]
    cfg.expr_frac = parse_expr_frac(cfg.expr_frac, domains)
    cfg.subdiv = {k: int(v) for k, v in parse_weights(cfg.subdiv, domains).items()} if cfg.subdiv else {}
    if cfg.subdiv and cfg.mm_aug_probs:
        raise SystemExit("--subdiv with --mm-aug: the multiplier groups do not go through MMSource.view_mesh")
    cfg.famos_exclude_list = sorted(x for x in cfg.famos_exclude.split(",") if x)
    if cfg.famos_exclude_list and not cfg.release:
        raise SystemExit("--famos-exclude only with --release")
    if cfg.expr_scale != 1.0 and cfg.mm_aug_probs:
        raise SystemExit("--expr-scale with --mm-aug: the multiplier groups do not go through MMSource.view_mesh")
    if cfg.release and cfg.mm_aug_probs:
        raise SystemExit("--release with --mm-aug: not supported (the multipliers build the sources without release)")
    # frozen code of massive.sbatch (slurm/code_snapshot.py): the version is that of the copy, not of the live repo
    cfg.code_version = os.environ.get("FORMA_CODE_VERSION", "")
    if cfg.provenance and not cfg.code_version:
        import subprocess
        try:
            git = ["git", "-C", str(S.REPO_ROOT)]
            cfg.code_version = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                                              timeout=30).stdout.strip()
            if subprocess.run(git + ["status", "--porcelain", "--", "v3_work"], capture_output=True, text=True,
                              timeout=60).stdout.strip():
                cfg.code_version += "+changes"     # uncommitted code: the recipe holds with THESE files
        except (OSError, subprocess.SubprocessError):
            cfg.code_version = ""
    t_load = time.time()
    uni = S.Unified()
    srcs = S.build_sources(domains, uni, v_max=cfg.v_max, v_work=cfg.v_work, **({"subdiv": cfg.subdiv} if cfg.subdiv else {}),
                           **({"release": True, "famos_exclude": cfg.famos_exclude_list} if cfg.release else {}),
                           **({"expr_scale": cfg.expr_scale} if cfg.expr_scale != 1.0 else {}))
    if cfg.release:
        print(f"[producer] model to be released: sources {domains}, FaMoS without {cfg.famos_exclude_list}", flush=True)
    if cfg.expr_scale != 1.0:
        print(f"[producer] amplitude of the 3DMM expressions x {cfg.expr_scale:g} (--expr-scale)", flush=True)
    if cfg.subdiv:
        print(f"[producer] 1-to-4 subdivision of the views: {cfg.subdiv}", flush=True)
    tg = None
    if cfg.canonical_gt:
        from targets import CanonTargets
        tg = CanonTargets(srcs)
        cfg.mm_factor = {d: tg.mm_factor(d, srcs[d]) for d in domains}
        print(f"[producer] E12 GT on the fly (fr, sr, S): frame {tg.describe()}; true mm per mm of the view "
              f"{cfg.mm_factor}", flush=True)
    aug = None
    if cfg.mm_aug_probs:
        aug = mm_aug_setup(cfg, domains)
        print(f"[producer] multipliers {cfg.mm_aug_probs} (rest pure) on templates {aug[1].templates}, "
              f"expressions from {aug[1].expr_sources}, validity {cfg.mm_aug_validate}", flush=True)
    XT.configure(cfg, domains)
    if cfg.xt_targets:
        print(f"[producer] cross-template views: p={cfg.xtemplate:g} per view, targets {cfg.xt_targets}", flush=True)
    if cfg.provenance:
        cfg.recipe = recipe(cfg, aug[1] if aug else None)
    sizes = {d: srcs[d].n_id for d in domains}
    if cfg.domain_sizes:
        sizes.update({k: int(v) for k, v in parse_weights(cfg.domain_sizes, domains).items()})
    cfg.probs = S.domain_probs(sizes, cfg.alpha)
    print(f"[producer] sources in {time.time() - t_load:.0f}s: " + "; ".join(
        f"{d} n_d={sizes[d]} p={cfg.probs[d]:.3f} {srcs[d].describe()}" for d in domains), flush=True)
    ring = Ring(cfg.ring, int(cfg.ring_gb * 2 ** 30))
    stats_dir(cfg, ring).mkdir(parents=True, exist_ok=True)
    for f in stats_dir(cfg, ring).glob("w*.json"):
        f.unlink()
    t0 = time.time()
    stop_at = t0 + cfg.duration if cfg.duration > 0 else 0.0
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(i, cfg, srcs, uni, stop_at, tg, aug), daemon=True)
             for i in range(cfg.n_proc)]
    for pr in procs:
        pr.start()

    def stop(*_):
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
    signal.signal(signal.SIGTERM, lambda *_: (stop(), sys.exit(0)))
    print(f"[producer] {cfg.n_proc} processes, k_eig={cfg.k_eig} evecs={cfg.evecs_dtype}, ring {ring.root} "
          f"({cfg.ring_gb:g} GiB), alpha={cfg.alpha} p={cfg.probs}, CPU {cfg.cpus or 'all'}; views per group "
          f"{cfg.views}, expression share {cfg.expr_frac}, discretizations {cfg.label_draw}", flush=True)
    if cfg.geom_only:
        print("[producer] GEOMETRY ONLY (--geom-only): no operator in the views (k = 0)", flush=True)
    if cfg.partial is not None:
        print(f"[producer] variable partiality (partial_aug.py): {json.dumps(cfg.partial)}", flush=True)
    last_v, last_t = 0, t0
    try:
        while any(pr.is_alive() for pr in procs):
            for pr in procs:
                pr.join(timeout=cfg.stats_every / len(procs))
            if time.time() - last_t >= cfg.stats_every:
                s = summarize(ring, t0, cfg)
                now = time.time()
                print(f"[producer] {now - t0:6.0f}s views {s['views']} ({(s['views'] - last_v) / (now - last_t):.1f}/s "
                      f"in the interval, steady {s['views_per_s_steady']:.1f}/s) groups {s['groups']} failed "
                      f"{s['failures']} | ring {s['ring']['shards']} shards {s['ring']['gib']:.2f} GiB "
                      f"seq {s['ring']['seq_min']}-{s['ring']['seq_max']}", flush=True)
                last_v, last_t = s["views"], now
    finally:
        stop()
        s = summarize(ring, t0, cfg)
        print("[producer] summary " + json.dumps(s), flush=True)
        if cfg.summary:
            Path(cfg.summary).parent.mkdir(parents=True, exist_ok=True)
            Path(cfg.summary).write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()

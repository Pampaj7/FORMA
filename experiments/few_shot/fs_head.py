#!/usr/bin/env python3
"""Adaptable protocol: the adapted head of R6 (PROTOCOL_CONFIRMATORY sect. 10, procedure of D5) with k labelled
identities of a new domain. Frozen encoder, head only.

    v3_work/unified_gt/run.sh experiments/few_shot/fs_head.py fit --workers 64      (fs.sbatch, node <host>; restartable)

Imported read-only: ``d3_stats`` (sources of D3, ``settings``, ``store_by_names``, ``gt_matrix``), ``d3_e2``
(``fit_e2``: loss rescaled per block and ``d3_head.fit``; ``blocks_for`` for the K0 check), ``d3_head``
(``Block``, ``calib_c``), ``diag`` (checkpoint, ``dp_per_unit``), ``fact_paired`` (embedding store of the matrix).

Per (arm, domain, k, q): sources = the 7 of D3 except the generator of the domain (``d3_stats.settings()['<T>|all']``,
T = hifi3d, facescape, faceverse for the two FaceVerse views, famos for FaMoS); block of the domain = the k adaptation
subjects (``fs_common.drawn``) x the 5 labels without crop (FaMoS: x the 10 sequences), x = u x dp_per_unit of the store
of the matrix (FaMoS: the latents of ``external_famos_id``), SR GT of the domain (``CANONICAL_GT/eval/<gt>_sr.npz`` x
dP_per_unit, the GTs of the sources of D3), pairs of different subjects and different labels; appended to the sources.
Fixed configuration r = 64, lambda = 1e-6, EQ weights (``d3_e2.fit_e2``), no CV nor refit; c of the head with
``d3_head.calib_c`` on the sources ONLY (the GT of the domain does not enter c). k = 0: the sources only (one head per
arm and excluded generator). K0 check: the ``joint`` head (8 sources, FLAME 0-99) with the same configuration
reproduces c and alpha / alpha0 of ``d3_e2_heads.csv`` within ``K0_REL`` relative (on the same node).

Outputs: ``HEADS/<arm>__<domain>__k<k>__q<q>.npz`` and ``HEADS/<arm>__k0__<T>.npz`` (``alpha``, ``W``, ``r``,
``lam``, ``alpha0``, ``nit``, ``success``, ``loss``, ``c``, ``dpu``, ``subjects`` = adaptation subjects, ``host``,
``seconds``); ``EVID/heads.json`` (K0, node, outcomes).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import fs_common as fc  # noqa: E402
import d3_e2 as E2  # noqa: E402
import d3_head as H  # noqa: E402
import d3_stats as S  # noqa: E402
import diag  # noqa: E402

K0_REL = 1e-6
FAMOS_EMB = fc.REPO / "datasets" / "FAMOS" / "external_id" / "eval" / "emb"
FAMOS_GT = S.GT_EVAL / "famos_test_sr.npz"
_DB: dict = {}          # complete blocks of the domain per (arm, domain), inherited by the workers (fork)
_DPU: dict = {}         # dp_per_unit per arm


def arm_info() -> dict:
    """Checkpoints and dp_per_unit of the arms: those of the calibration (like ``d5_fewshot.main_fit``)."""
    info = {"ckpt": {}, "dpu": {}}
    for arm in fc.ARMS:
        _, _, ck = S.store_by_names(diag.CALIB_EMB / arm / "embeddings.npz", diag.set_names("bfm"))
        info["ckpt"][arm], info["dpu"][arm] = ck, diag.dp_per_unit(ck)
    return info


def patch_fact_paired():
    """The neutral FaceVerse view in ``fact_paired`` (like ``fm_eval.main``: in memory, the module is not touched)."""
    import fact_paired as fp
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")
    fp.FORM_DIR["fvn"] = os.path.relpath(S.NEUTRAL_EMB, fp.EVAL)
    return fp


def store_Z(domain: str, keys: list) -> dict:
    """{arm: (Z on the ``keys`` (subject, topology), checkpoint)} from the store of the matrix
    (``fact_paired.embeddings``, like ``fact_paired.model_columns``)."""
    fp = patch_fact_paired()
    dom = fp.VIEWS[domain][0]
    out = {}
    for pre, v, e in fp.MODELS:
        if pre not in fc.ARMS:
            continue
        p = fp.embeddings(dom, v, e)
        with np.load(p, allow_pickle=True) as z:
            Z = np.asarray(z["Z"], np.float64)
            kz = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
            ck = Path(str(z["checkpoint"]))
        pos = {k: r for r, k in enumerate(kz)}
        miss = [k for k in keys if k not in pos]
        if miss:
            raise SystemExit(f"{domain} {pre}: {len(miss)} meshes missing from the store {p} (e.g. {miss[:2]})")
        out[pre] = (Z[[pos[k] for k in keys]], ck)
    return out


def domain_subjects(domain: str) -> list[str]:
    """Subjects of the domain in string order (the order of the rows and of the counts of the matrix)."""
    if domain == fc.FAMOS:
        with np.load(FAMOS_EMB / f"{fc.ARMS[0]}.npz") as z:
            return sorted({str(n).split("_GTready_")[0] for n in z["names"]})
    import blmm
    return sorted(blmm.subjects(domain))


def gt_sub(domain: str, subjects: list[str]) -> np.ndarray:
    """SR GT (physical d_P) between the subjects, in the given order; symmetric, diagonal 0, positive elsewhere."""
    path = FAMOS_GT if domain == fc.FAMOS else S.GT_EVAL / f"{S.GT_SET[domain]}_sr.npz"
    gn, G = S.gt_matrix(path, "sr")
    pos = {str(s): k for k, s in enumerate(gn)}
    ii = np.asarray([pos[s] for s in subjects])
    Gs = np.asarray(G, np.float64)[np.ix_(ii, ii)]
    if not (np.allclose(Gs, Gs.T) and np.all(np.diag(Gs) == 0) and np.all(Gs[~np.eye(len(ii), dtype=bool)] > 0)):
        raise SystemExit(f"{domain}: GT not symmetric or with zeros off the diagonal")
    return Gs


def domain_block(arm: str, domain: str, info: dict) -> H.Block:
    """The block of ALL the subjects of the domain (``take`` restricts it to the adaptation): meshes without crop
    (subject x label), x = u x dp_per_unit, G = SR GT between the sorted subjects."""
    subjects = domain_subjects(domain)
    if domain == fc.FAMOS:
        with np.load(FAMOS_EMB / f"{arm}.npz") as z:
            names = [str(n) for n in z["names"]]
            Z = np.asarray(z["Z"], np.float64)
        import ei
        if ei.CKPT[arm].resolve() != info["ckpt"][arm].resolve():           # K4: same checkpoint as the calibration
            raise SystemExit(f"{arm}: FaMoS latents from {ei.CKPT[arm]}, expected {info['ckpt'][arm]}")
        keys = [tuple(n.split("_GTready_")) for n in names]
        labels = sorted({t for _, t in keys})
    else:
        keys = [(s, t) for s in subjects for t in fc.NOCROP]
        Zs = store_Z(domain, keys)
        Z, ck = Zs[arm]
        if ck.resolve() != info["ckpt"][arm].resolve():
            raise SystemExit(f"{domain} {arm}: checkpoint {ck}, expected {info['ckpt'][arm]}")
        labels = list(fc.NOCROP)
    if not np.isfinite(Z).all() or Z.shape[1] != 257:
        raise SystemExit(f"{domain} {arm}: latents not finite or not [s, u]")
    spos = {s: k for k, s in enumerate(subjects)}
    subj = np.asarray([spos[s] for s, _ in keys])
    lab = np.asarray([labels.index(t) for _, t in keys])
    if np.bincount(subj, minlength=len(subjects)).min() != len(labels):
        raise SystemExit(f"{domain} {arm}: not all the labels for every subject")
    return H.Block(Z[:, 1:] * info["dpu"][arm], subj, lab, gt_sub(domain, subjects), domain)


def build(info: dict) -> None:
    for arm in fc.ARMS:
        S.build_sources(arm, info)
        for d in fc.DOMAINS + (fc.FAMOS,):
            _DB[(arm, d)] = domain_block(arm, d, info)


def sources(arm: str, domain: str) -> list[H.Block]:
    srcs = S.settings()[f"{fc.TARGET[domain]}|all"]
    if fc.TARGET[domain] in srcs:
        raise SystemExit(f"{domain}: the generator of the domain among the sources")
    return [S._B[(arm, s)] for s in srcs]


def _fit(task):
    arm, domain, k, q = task
    t0 = time.time()
    src = sources(arm, domain)
    if k:
        A, _ = fc.drawn(domain, k, q)
        blocks = src + [_DB[(arm, domain)].take(A)]
    else:
        A, blocks = np.zeros(0, dtype=int), src
    head = E2.fit_e2(blocks, fc.R_HEAD, fc.LAM_HEAD)                              # EQ, loss rescaled per block
    c = H.calib_c(lambda b, i, j: head.dist(b.X[i], b.X[j]), src)               # the sources ONLY
    nt = int(len(np.unique(blocks[-1].subj))) if k else 0
    fc.atomic_savez(fc.head_path(arm, domain, k, q), alpha=head.alpha, W=head.W, r=head.r, lam=head.lam,
                    alpha0=head.alpha0, nit=head.nit, success=head.success, loss=head.loss, c=c,
                    dpu=_DPU[arm], subjects=A, n_target=nt,
                    sources=np.asarray([b.name for b in src]), host=socket.gethostname(), seconds=time.time() - t0)
    return task, time.time() - t0


def _k0(arm):
    """K0: the ``joint`` head of D3 e2 with the configuration of R6 (like ``conf_head.step_fit``)."""
    blocks = E2.blocks_for(arm, "joint")
    h = E2.fit_e2(blocks, fc.R_HEAD, fc.LAM_HEAD)
    c = H.calib_c(lambda b, i, j: h.dist(b.X[i], b.X[j]), blocks)
    return arm, {"c": c, "alpha_over_alpha0": h.alpha / h.alpha0, "nit": h.nit, "success": h.success}


def k0_reference(arm: str) -> dict:
    for r in csv.DictReader(open(diag.EV / "d3_e2_heads.csv")):
        if r["kind"] == "e2" and r["arm"] == arm and r["setting"] == "joint":
            if (int(r["r"]), float(r["lambda"])) != (fc.R_HEAD, fc.LAM_HEAD):
                raise SystemExit(f"{arm}: joint configuration {r['r']}, {r['lambda']} different from that of R6")
            return {"c": float(r["c"]), "alpha_over_alpha0": float(r["alpha_over_alpha0"]), "nit": int(r["nit"])}
    raise SystemExit(f"{arm}: e2 / joint row missing from d3_e2_heads.csv")


def main_fit(a) -> None:
    t0 = time.time()
    info = arm_info()
    _DPU.update(info["dpu"])
    build(info)
    fc.check_draws()
    tasks = fc.head_tasks()
    todo = [x for x in tasks if not fc.head_path(*x).exists()]
    todo.sort(key=lambda x: -x[2])                                              # the largest blocks first
    print(f"[fs-head] {len(tasks)} heads, {len(todo)} to do, host {socket.gethostname()} "
          f"({time.time() - t0:.0f}s)", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        k0 = pool.map_async(_k0, fc.ARMS, chunksize=1)
        for n, (task, sec) in enumerate(pool.imap_unordered(_fit, todo, chunksize=1), 1):
            if n % 10 == 0 or n == len(todo):
                print(f"[fs-head] {n} / {len(todo)} (last {task}, {sec:.0f}s; {time.time() - t0:.0f}s)", flush=True)
        k0 = dict(k0.get())
    rep = {"K0": {}, "host": socket.gethostname(), "node_required": fc.NODE_HEAD, "r": fc.R_HEAD, "lambda": fc.LAM_HEAD,
           "dpu": info["dpu"], "checkpoints": {k: str(v) for k, v in info["ckpt"].items()}}
    for arm, x in k0.items():
        ref = k0_reference(arm)
        x.update(reference=ref, rel_c=abs(x["c"] / ref["c"] - 1.0),
                 rel_alpha=abs(x["alpha_over_alpha0"] / ref["alpha_over_alpha0"] - 1.0))
        x["pass"] = bool(x["rel_c"] <= K0_REL and x["rel_alpha"] <= K0_REL)
        rep["K0"][arm] = x
    fits = []
    for task in tasks:
        with np.load(fc.head_path(*task)) as z:
            fits.append({"task": list(task), "success": bool(z["success"]), "nit": int(z["nit"]), "c": float(z["c"]),
                         "alpha_over_alpha0": float(z["alpha"] / z["alpha0"]), "seconds": float(z["seconds"]),
                         "host": str(z["host"]), "n_target": int(z["n_target"])})
    rep.update(n=len(fits), success=sum(f["success"] for f in fits), hosts=sorted({f["host"] for f in fits}),
               nit_min=min(f["nit"] for f in fits), nit_max=max(f["nit"] for f in fits),
               seconds_median=float(np.median([f["seconds"] for f in fits])), fits=fits,
               sources={d: list(S.settings()[f"{fc.TARGET[d]}|all"]) for d in fc.DOMAINS + (fc.FAMOS,)},
               seconds=time.time() - t0, **fc.stamp())
    fc.atomic_json(fc.EVID / "heads.json", rep)
    print(f"[fs-head] finished: {rep['success']} / {rep['n']} with success, K0 "
          f"{ {a_: (x['pass'], x['rel_c'], x['rel_alpha']) for a_, x in rep['K0'].items()} } ({time.time() - t0:.0f}s)",
          flush=True)


def load_head(path: Path) -> tuple[H.Head, float, dict]:
    with np.load(path) as z:
        h = H.Head(float(z["alpha"]), np.asarray(z["W"]), int(z["r"]), float(z["lam"]), float(z["alpha0"]),
                   int(z["nit"]), bool(z["success"]), float(z["loss"]))
        meta = {"c": float(z["c"]), "subjects": np.asarray(z["subjects"]), "host": str(z["host"]),
                "success": bool(z["success"]), "nit": int(z["nit"]), "dpu": float(z["dpu"])}
    return h, meta["c"], meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("fit",))
    p.add_argument("--workers", type=int, default=64)
    a = p.parse_args()
    main_fit(a)


if __name__ == "__main__":
    main()

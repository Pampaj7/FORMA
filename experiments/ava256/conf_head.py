#!/usr/bin/env python3
"""Ava-256, confirmatory test: R6 fitted head (PROTOCOL_CONFIRMATORY, sect. 10), the D5 procedure with the block
of the domain from spec appended to the 8 sources of ``joint``. Acceptance-tested on HIFI3D with the SAME code (spec
``experiments/ava256/spec/hifi3d_full.json``: block = the NOT evaluated HIFI3D pool of D3, compared with the block of
``d3_stats.build_sources``).

    v3_work/unified_gt/run.sh experiments/ava256/conf_head.py block --spec <json>        (only the block and the checks)
    v3_work/unified_gt/run.sh experiments/ava256/conf_head.py fit --spec <json> --workers 2    (node <host>, conf.sbatch)

Imported read-only: ``d3_stats`` (embeddings and GT of the sources, ``make_block``, ``gt_matrix``,
``store_by_names``), ``d3_e2`` (``blocks_for(arm, "joint")``: the 8 sources with FLAME at half weight, ``fit_e2``: loss
rescaled per block and ``d3_head.fit``), ``d3_head`` (``calib_c``), ``diag`` (checkpoint, ``dp_per_unit``).

Domain block (``head`` of the spec): ``subjects`` x the 5 labels without crop (``diag.LABELS``), embedding of the seed
(``head.embeddings[<arm>]``, same checkpoint as the calibration: K4), x = u x dp_per_unit, SR GT
(``head.gt_sr``, ``d3_stats.gt_matrix``: D_orig x dP_per_unit of the json), pairs of different subjects and different
labels (``d3_head.Block.pairs``); Ava-256: 56 x 5, 1,540 x 20 = 30,800 pairs.

``fit`` per arm: configuration (r, lambda) = ``d3_e2_heads.csv`` row ``e2`` / ``joint`` of the arm, checked
against the spec (r = 64, lambda = 1e-6). K0 check (no domain data): the head with only the 8 sources, same
configuration, must reproduce c and alpha / alpha0 of that row within ``K0_REL`` relative; if not, the deviation is reported and
it proceeds (like K0 of D5). Then the head on the 8 sources + the block (EQ weights: ``d3_head.Problem``, each block 1/9),
c of the head with ``calib_c`` on ONLY the 8 sources (the GT of the domain enters no c). No refit: node, job,
``success`` and iterations are recorded. v7: ``fit`` runs ONLY on node ``head.node`` (``conf_common.require_host``) and, with ``freeze``, does not overwrite an
existing ``<work>/head/<arm>.npz`` (a single head per seed, sect. 10). v8, resumption after an interruption between the
arms (``resume``): an arm with a whole ``head/<arm>.npz`` (read with ``load_head``) and its sha256 recorded
in the evidence json (``npz_sha256``, written AFTER the npz) is skipped; an npz without json, with different sha or unreadable
stops the job (decision). Outputs ``<work>/head/<arm>.npz`` (``alpha``, ``W``, ``r``, ``lam``,
``alpha0``, ``nit``, ``success``, ``loss``, ``c``, ``dpu``, ``host``) and ``<evidence>/head/<arm>.json``.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS.parent / "diagnostics"))
sys.path.insert(0, str(THIS))
import conf_common as cc  # noqa: E402
import d3_e2 as E2  # noqa: E402
import d3_head as H  # noqa: E402
import d3_stats as S  # noqa: E402
import diag  # noqa: E402

K0_REL = 1e-6


def info_of(arm: str) -> dict:
    """Checkpoint and dp_per_unit of the arm (those of the calibration, like ``d5_fewshot.main_fit``)."""
    _, _, ck = S.store_by_names(diag.CALIB_EMB / arm / "embeddings.npz", diag.set_names("bfm"))
    return {"ckpt": {arm: ck}, "dpu": {arm: diag.dp_per_unit(ck)}}


def config(arm: str) -> tuple[int, float]:
    for r in csv.DictReader(open(diag.EV / "d3_e2_heads.csv")):
        if r["kind"] == "e2" and r["arm"] == arm and r["setting"] == "joint":
            return int(r["r"]), float(r["lambda"])
    raise SystemExit(f"{arm}: row e2 / joint missing from d3_e2_heads.csv")


def k0_reference(arm: str) -> dict:
    for r in csv.DictReader(open(diag.EV / "d3_e2_heads.csv")):
        if r["kind"] == "e2" and r["arm"] == arm and r["setting"] == "joint":
            return {"c": float(r["c"]), "alpha_over_alpha0": float(r["alpha_over_alpha0"]), "nit": int(r["nit"])}
    raise SystemExit(f"{arm}: row e2 / joint missing")


def spec_block(s: dict, arm: str, info: dict) -> H.Block:
    """The domain block of the spec (``head``), with the K4 (checkpoint) and size checks."""
    h = s["head"]
    names = sorted(f"{x}_GTready_{lab}.npz" for x in h["subjects"] for lab in diag.LABELS)
    names, Z, ck = S.store_by_names(cc.rp(h["embeddings"][arm]), names)
    if ck.resolve() != info["ckpt"][arm].resolve():
        raise SystemExit(f"{arm}: block embedding with checkpoint {ck}, expected {info['ckpt'][arm]}")
    if not np.isfinite(Z).all():
        raise SystemExit(f"{arm}: non-finite block embeddings")
    gn, G = S.gt_matrix(cc.rp(h["gt_sr"]), "sr")
    b = S.make_block(names, Z, gn, G, info["dpu"][arm], s["name"])
    if len(b.G) != len(h["subjects"]) or len(names) != len(h["subjects"]) * len(diag.LABELS):
        raise SystemExit(f"{arm}: block of {len(b.G)} subjects and {len(names)} meshes")
    return b


def block_report(b: H.Block) -> dict:
    i, j = H.pair_index(b)
    return {"subjects": int(len(b.G)), "meshes": int(len(b.X)), "pairs": int(len(i)), "p": int(b.X.shape[1])}


def step_block(spec: Path) -> None:
    """The block for each arm; in the acceptance tests also the comparison with the block of ``d3_stats.build_sources`` of the
    source ``head.compare_source`` (same X, subjects, labels, G)."""
    s = cc.load(spec)
    if s.get("freeze"):
        cc.verify(s)
    out = {}
    for arm in s["head"]["arms"]:
        info = info_of(arm)
        b = spec_block(s, arm, info)
        rep = block_report(b)
        src = s["head"].get("compare_source")
        if src:
            S.build_sources(arm, info)
            ref = S._B[(arm, src)]
            rep["compare_source"] = src
            rep["equal"] = {k: bool(np.array_equal(getattr(b, k), getattr(ref, k))) for k in ("X", "subj", "lab", "G")}
            rep["X_max_abs_diff"] = float(np.abs(b.X - ref.X).max())
        out[arm] = rep
    cc.atomic_json(cc.evidence(s) / "head" / "block.json", {"spec": s["_path"], "arms": out, **cc.stamp()})
    print(f"[conf-head] block {s['name']}: {json.dumps(out)}", flush=True)
    bad = [a for a, r in out.items() if "equal" in r and not all(r["equal"].values())]
    if bad:
        raise SystemExit(f"block different from that of d3_stats: {bad}")


def step_fit(spec: Path) -> None:
    s = cc.load(spec)
    cc.require_host(s["head"]["node"], "R6 head")                  # v7: node of D3 e2 and D5 (sect. 10)
    if s.get("freeze"):
        cc.verify(s)
    for arm in s["head"]["arms"]:
        if resume(cc.work(s) / "head" / f"{arm}.npz", cc.evidence(s) / "head" / f"{arm}.json", bool(s.get("freeze"))):
            print(f"[conf-head] {arm}: head already complete (whole npz, sha256 recorded), skipping", flush=True)
            continue
        t0 = time.time()
        info = info_of(arm)
        r, lam = config(arm)
        if (r, lam) != (int(s["head"]["r"]), float(s["head"]["lambda"])):
            raise SystemExit(f"{arm}: configuration {r, lam} different from that of the spec")
        S.build_sources(arm, info)
        blocks = E2.blocks_for(arm, "joint")
        # K0: only the 8 sources, no domain data
        h0 = E2.fit_e2(blocks, r, lam)
        c0 = H.calib_c(lambda b, i, j: h0.dist(b.X[i], b.X[j]), blocks)
        ref = k0_reference(arm)
        k0 = {"c": c0, "alpha_over_alpha0": h0.alpha / h0.alpha0, "nit": h0.nit, "success": h0.success,
              "reference": ref, "rel_c": abs(c0 / ref["c"] - 1.0),
              "rel_alpha": abs(h0.alpha / h0.alpha0 / ref["alpha_over_alpha0"] - 1.0)}
        k0["pass"] = k0["rel_c"] <= K0_REL and k0["rel_alpha"] <= K0_REL
        if s.get("shakedown") and not s["head"].get("fit_block", False):
            rep = {"arm": arm, "K0": k0, "r": r, "lambda": lam, "host": socket.gethostname(), **cc.stamp()}
            cc.atomic_json(cc.evidence(s) / "head" / f"{arm}.json", rep)
            print(f"[conf-head] {arm}: K0 {json.dumps(k0)} ({time.time() - t0:.0f}s)", flush=True)
            continue
        b = spec_block(s, arm, info)
        head = E2.fit_e2(blocks + [b], r, lam)                     # EQ: each block 1/9, rescaled loss
        c = H.calib_c(lambda bb, i, j: head.dist(bb.X[i], bb.X[j]), blocks)   # ONLY the 8 sources
        out = cc.work(s) / "head" / f"{arm}.npz"
        diag.atomic_savez(out, alpha=head.alpha, W=head.W, r=head.r, lam=head.lam, alpha0=head.alpha0, nit=head.nit,
                          success=head.success, loss=head.loss, c=c, dpu=info["dpu"][arm],
                          checkpoint=str(info["ckpt"][arm]), host=socket.gethostname())
        rep = {"arm": arm, "K0": k0, "r": r, "lambda": lam, "alpha_over_alpha0": head.alpha / head.alpha0,
               "nit": head.nit, "success": head.success, "loss": head.loss, "c": c, "block": block_report(b),
               "sources": [x.name for x in blocks], "host": socket.gethostname(), "seconds": time.time() - t0,
               "npz": str(out), "npz_sha256": cc.sha256(out), "modules_sha256": cc.loaded_modules(), **cc.stamp()}
        cc.atomic_json(cc.evidence(s) / "head" / f"{arm}.json", rep)
        print(f"[conf-head] {arm}: success {head.success}, nit {head.nit}, c {c:.6f}, K0 {k0['pass']} "
              f"({time.time() - t0:.0f}s)", flush=True)


def resume(npz: Path, evjson: Path, freeze: bool) -> bool:
    """With ``freeze``: True = arm already complete (whole npz and sha256 equal to that of the json), skipped; npz missing
    = to do (False); npz without json, different sha or unreadable npz = SystemExit (no refit, sect. 10 and 12). Without
    ``freeze`` (acceptance tests) it is redone."""
    if not freeze or not npz.exists():
        return False
    try:
        load_head(npz)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"{npz}: unreadable head ({exc}), no refit: decision")
    rec = json.loads(evjson.read_text()) if evjson.exists() else {}
    if rec.get("npz_sha256") != cc.sha256(npz):
        raise SystemExit(f"{npz}: sha256 not recorded in {evjson} (interruption between npz and json?), no refit")
    return True


def check_host(meta: dict, node: str) -> None:
    """The head read by the evaluator must come from node ``head.node`` (v7)."""
    if str(meta["host"]).split(".")[0] != node.split(".")[0]:
        raise SystemExit(f"R6 head computed on {meta['host']}, mandated {node}")


def load_head(path: Path) -> tuple[H.Head, float, dict]:
    """(head, c, meta) of ``fit`` for the evaluator."""
    with np.load(path) as z:
        h = H.Head(float(z["alpha"]), np.asarray(z["W"]), int(z["r"]), float(z["lam"]), float(z["alpha0"]),
                   int(z["nit"]), bool(z["success"]), float(z["loss"]))
        meta = {"c": float(z["c"]), "dpu": float(z["dpu"]), "checkpoint": str(z["checkpoint"]), "host": str(z["host"]),
                "success": bool(z["success"]), "nit": int(z["nit"])}
    return h, meta["c"], meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("block", "fit"))
    p.add_argument("--spec", type=Path, required=True)
    a = p.parse_args()
    step_block(a.spec) if a.step == "block" else step_fit(a.spec)


if __name__ == "__main__":
    main()

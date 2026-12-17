#!/usr/bin/env python3
"""GT of the 56 Ava-256 calibration subjects and check of the calibration views (12 October 2026, BEFORE any
evaluation).

    v3_work/unified_gt/run.sh experiments/ava256/ava_calib.py gt [--dry-run]   (once only: writes and freezes the GT)
    v3_work/unified_gt/run.sh experiments/ava256/ava_calib.py views     (calibration views against the evaluated ones)
    v3_work/unified_gt/run.sh experiments/ava256/ava_calib.py verify    (verify_frozen() + verify_frozen_supp() + verify_calib())
    v3_work/unified_gt/run.sh experiments/ava256/ava_calib.py extend    (once: file fingerprints, after the internal review of 12 October)

CONFIRMATORY: do not evaluate before the confirmatory protocol (README). No method, no distance of a method,
no Spearman. Of the GT of the 200 evaluated subjects ONLY the fingerprints are computed; of the calibration GT, n pairs and range.

``gt``: the SAME procedure as ``ava_gt.main`` for the GT of the test, with the same functions imported and unmodified:
``ava_gt.load`` (neutrals on the unified region), domain frame u = 1, R = I, t = 0, ``train_fr_sr.factor`` on ALL the
256 valid ones, then ``train_fr_sr.save_eval`` on the subset: there the evaluation rows, here the calibration rows (order
of ``split.json``). The batch matters: the IRLS iterations of ``Canon.rigid_robust`` are shared by the whole batch (it
stops when all converge), so the fingerprints are reproduced only with the procedure on the 256; from the 56 alone the rows
change by about 3e-8 relative (internal review check of 12 October). Checks before writing:
  - ``verify_frozen()`` before and after (GT of the 200, views and scale table unchanged);
  - the GTs ``ava256_eval_*`` and ``ava256_all_*`` recomputed in a temporary folder (then deleted, the numbers are not
    read) must have the frozen fingerprints: same procedure, bit for bit;
  - the calibration GT in mm matches the calibration block of ``ava256_all`` (within float32 rounding):
    it confirms only the subset (rows and order) and the normalization (``D_orig`` x unit), NOT the independence of the
    rows from the batch (both come from the same ``F`` on the 256).
Outputs: ``datasets/AVA256/calib_gt/ava256_calib_{fr,sr}.npz`` + json (format of ``save_eval``),
``ava256_calib_centroid_size.npz``, ``ids.json``; then read-only (files and folder). Fingerprints (``ava_gt.content_sha256``)
in ``experiments/ava256/calib_manifest.json`` (in git) and in ``datasets/AVA256/calib_gt/FROZEN_CALIB.json``. With the folder
present ``gt`` refuses to rewrite: regenerating requires a decision.

``verify_calib()``: the function that the calibration tools call (together with ``ava_freeze.verify_frozen()`` and
``verify_frozen_supp()``) before reading the calibration GT: it recomputes the fingerprints and compares them with those in git; a single mismatch ->
RuntimeError. Fingerprints: content of the GTs (``D_orig`` and names, centroid size) and sha256 of the BYTES of EVERY file in
``calib_gt/`` (json with ``mm_per_unit``, ``ids.json``, ``FROZEN_CALIB.json``); a missing, extra or different file counts.
``extend``: adds the file fingerprints to ``calib_manifest.json`` from the frozen files as they are (the GT is not
regenerated; ``FROZEN_CALIB.json`` stays the copy of the manifest of 12 October, without these fingerprints).

``views``: the ``calib_view`` view against the ``eval_view``, one mesh (or one pair of topologies of the same person) at
a time, no distance between subjects:
  - split: ``ac.split()`` recomputed = ``split.json`` in git = ``datasets/AVA256/gt/split.json``; 56 + 200 disjoint;
  - completeness: 56 x 6 meshes (the 6 topologies of the protocol), names = calibration ids, no evaluated id and vice versa;
    symlinks to ``topo/ava<row>_GTready_<topology>.npz`` of the right person; ``content_sha256.txt`` and
    ``labels.json`` consistent; no GT in the view; scale table with the same names and positive areas;
  - consistency with the evaluated views, per topology: vertices and triangles, mean edge, boundary loops, degenerate triangles,
    unused vertices; original and noisy with the same triangles in all 256 persons; noisy = displaced original
    (RMS mm); crop different from the original (fraction of vertices kept).
Output: ``experiments/ava256/calib_view_check.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ava_common as ac  # noqa: E402
import ava_freeze as af  # noqa: E402

CALIB_DIR = ac.DATA_ROOT / "calib_gt"
CALIB_FROZEN = CALIB_DIR / "FROZEN_CALIB.json"
MANIFEST = ac.SUMMARY_DIR / "calib_manifest.json"
VIEW_CHECK = ac.SUMMARY_DIR / "calib_view_check.json"
NAME = "ava256_calib"
TOPOLOGIES = ("original", "remesh", "crop", "noisy", "down8k", "up60k")
SHARED_F = ("original", "noisy")                 # same triangles for all persons (shared subdivided patch)
BLOCK_TOL = 1e-5                                 # relative tolerance (float32) against the ava256_all block


def calib_sha256(path: Path) -> str:
    """Like ``ava_gt.content_sha256`` (= ``ava_freeze.gt_sha256``): ``D_orig`` float32 and names."""
    return af.gt_sha256(path)


def size_sha256(path: Path) -> str:
    with np.load(path) as z:
        h = hashlib.sha256(np.ascontiguousarray(z["S"], dtype="<f8").tobytes())
        h.update("\n".join(str(s) for s in z["names"]).encode())
    return h.hexdigest()


def content_fingerprints(root: Path = CALIB_DIR) -> dict:
    return {f"{NAME}_fr": calib_sha256(root / f"{NAME}_fr.npz"), f"{NAME}_sr": calib_sha256(root / f"{NAME}_sr.npz"),
            f"{NAME}_centroid_size": size_sha256(root / f"{NAME}_centroid_size.npz")}


def fingerprints(root: Path = CALIB_DIR) -> dict:
    """Content of the GTs and bytes of every file in the folder (``files``: paths relative to the folder)."""
    return {**content_fingerprints(root), "files": af.tree_sha256(root, {".": True})}


def verify_calib(root: Path = CALIB_DIR, manifest: Path = MANIFEST) -> dict:
    """Fingerprint check of the calibration GT, to be called (with ``ava_freeze.verify_frozen()`` and
    ``verify_frozen_supp()``) before reading it. Returns the fingerprints; if a single one differs from those in git it raises RuntimeError."""
    ref = json.loads(Path(manifest).read_text())["fingerprints"]
    try:
        cur = fingerprints(root)
    except FileNotFoundError as e:
        raise RuntimeError(f"Ava-256: calibration GT missing ({e})") from e
    diff = [k for k, v in ref.items() if k != "files" and cur.get(k) != v]
    if "files" not in ref:
        diff.append("files: file fingerprints absent from the manifest")
    else:
        diff += af.tree_diff(ref["files"], cur["files"])
    if diff:
        raise RuntimeError(f"Ava-256: calibration GT different from the frozen one ({manifest}): {diff}")
    return cur


def q3(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


# ------------------------------------------------------------------------------------------------ calibration GT

def stage_gt(dry_run: bool = False) -> None:
    """``dry_run``: all checks, calibration GT in a temporary folder (fingerprints printed), nothing written
    in the data nor in git."""
    if CALIB_DIR.exists():
        raise SystemExit(f"{CALIB_DIR} already exists: calibration GT frozen (regenerating: decision)")
    t0 = time.time()
    frozen = af.verify_frozen()                       # before: GT of the 200, views, scale as in git
    import ava_gt as ag                              # noqa: E402  (same functions as the GT of the test)
    tfs, Canon, C = ag.tfs, ag.Canon, ag.C

    # as in ava_gt.main, rows 1-6 of the GT
    cn = Canon()
    data = ag.load()
    caps, valid = data["caps"], data["valid"]
    iv = np.flatnonzero(valid)
    cn.frames[ag.NAME] = {"u": ag.U_MM, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
    sp = ac.split()
    pos = {caps[i]["ava_id"]: k for k, i in enumerate(iv)}
    ie = np.array([pos[a] for a in sp["evaluation"] if a in pos])
    ic = np.array([pos[a] for a in sp["calibration"] if a in pos])
    ids = [caps[i]["view_id"] for i in iv]
    F = tfs.factor(cn, ag.NAME, data["P"][iv])

    # the procedure reproduces the frozen GTs (fingerprints only: the numbers of the evaluated subjects are not read)
    with tempfile.TemporaryDirectory(prefix="ava_calib_") as tmp:
        tfs.EVAL_DIR = Path(tmp)
        tfs.save_eval(f"{ag.NAME}_all", ids, F, cn.sp.A)
        tfs.save_eval(f"{ag.NAME}_eval", [ids[k] for k in ie], ag.subset(F, ie), cn.sp.A)
        repro = {f"ava256_{s}_{k}": af.gt_sha256(Path(tmp) / f"{ag.NAME}_{s}_{k}.npz")
                 for s in ("eval", "all") for k in ("fr", "sr")}
    bad = [k for k, v in repro.items() if v != frozen["gt"][k]]
    if bad:
        raise SystemExit(f"the procedure does not reproduce the frozen GTs: {bad} (writing nothing)")

    # calibration GT, in the new folder (written separately, then renamed)
    names = [ids[k] for k in ic]
    with open(ac.SUMMARY_DIR / "split.json") as f:
        if names != json.load(f)["calibration_view_ids"]:
            raise SystemExit("calibration rows different from split.json")
    work = CALIB_DIR.with_name(CALIB_DIR.name + ".tmp")
    if dry_run:
        work = Path(tempfile.mkdtemp(prefix="ava_calib_dry_")) / CALIB_DIR.name
    elif work.exists():
        raise SystemExit(f"{work} exists: leftover of an interrupted run, to be removed by hand")
    tfs.EVAL_DIR = work
    work.mkdir(parents=True)
    D = tfs.save_eval(NAME, names, ag.subset(F, ic), cn.sp.A)
    rows = [{"view_id": caps[iv[k]]["view_id"], "ava_id": caps[iv[k]]["ava_id"], "capture": caps[iv[k]]["capture"]}
            for k in ic]
    C.save_json(work / "ids.json", {"note": f"rows of {NAME}_* (the {len(ic)} calibration subjects, order of "
                                            "split.json); NEVER evaluated, by any method", "calib": rows})

    # calibration block of ava256_all (frozen GT), in mm: confirms subset and normalization, NOT
    # the independence of the rows from the batch (same F on the 256; see the docstring)
    block = {}
    for k in ("fr", "sr"):
        with np.load(ac.GT_DIR / f"ava256_all_{k}.npz") as z:
            all_names = [str(s) for s in z["names"]]
            sel = np.array([all_names.index(n) for n in names])
            unit = json.loads((ac.GT_DIR / f"ava256_all_{k}.json").read_text())[tfs.UNIT[k][0]]
            B = z["D_orig"].astype(np.float64)[np.ix_(sel, sel)] * unit
        with np.load(work / f"{NAME}_{k}.npz") as z:
            G = z["D_orig"].astype(np.float64) * json.loads((work / f"{NAME}_{k}.json").read_text())[tfs.UNIT[k][0]]
        err = float(np.abs(G - B).max() / np.abs(B).max())
        block[k] = {"max_rel_diff": err, "inside_tol": bool(err <= BLOCK_TOL)}
        del B, G
    if not all(b["inside_tol"] for b in block.values()):
        raise SystemExit(f"calibration GT different from the ava256_all block: {block} (not freezing)")

    if dry_run:
        print(json.dumps({"dry_run": True, "frozen_gt_reproduced": {k: v == frozen["gt"][k] for k, v in repro.items()},
                          "block_of_ava256_all": block, "fingerprints": content_fingerprints(work)}, indent=1), flush=True)
        shutil.rmtree(work.parent)
        return
    work.rename(CALIB_DIR)
    fp = content_fingerprints()
    iu = np.triu_indices(len(ic), 1)
    man = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "rule": __doc__.split("``verify_calib()``")[0].split("``gt``:")[1].strip(),
           "files": f"datasets/AVA256/calib_gt/{NAME}_{{fr,sr}}.npz (D_orig / maximum, json with the unit), "
                    f"{NAME}_centroid_size.npz, ids.json",
           "split": {"n_calibration": int(len(ic)), "n_evaluation": int(len(ie)), "salt": ac.SPLIT_SALT},
           "procedure_check": {"frozen_gt_reproduced": {k: v == frozen["gt"][k] for k, v in repro.items()},
                               "block_of_ava256_all": block, "tolerance": BLOCK_TOL},
           "descriptive": {"n_subjects": int(len(ic)), "n_pairs": int(len(iu[0])),
                           "fr_mm": q3(D["fr"][iu]), "sr_dP": q3(D["sr"][iu]),
                           "note": "only the GT of the 56 calibration subjects; no method"},
           "fingerprints": fp}
    C.save_json(CALIB_FROZEN, man)                   # the marker has the content fingerprints
    n = af._readonly(CALIB_DIR)
    man["fingerprints"] = fingerprints()              # in git also the bytes of every file, marker included
    C.save_json(MANIFEST, man)
    verify_calib()
    af.verify_frozen()                                # after: nothing has changed in the frozen data
    print(f"[ava-calib] calibration GT: {len(ic)} subjects, {n} entries read-only ({time.time() - t0:.0f}s)",
          flush=True)
    print(json.dumps({k: man[k] for k in ("procedure_check", "descriptive", "fingerprints")}, indent=1), flush=True)


def stage_extend() -> None:
    """File fingerprints added to the manifest of the already frozen calibration GT (no regeneration)."""
    man = json.loads(MANIFEST.read_text())
    if "files" in man["fingerprints"]:
        raise SystemExit(f"{MANIFEST}: file fingerprints already present")
    cur = fingerprints()
    old = dict(man["fingerprints"])
    if any(cur[k] != v for k, v in old.items()):
        raise SystemExit(f"{CALIB_DIR}: content different from the manifest, not extending")
    man["rule"] = __doc__.split("``verify_calib()``")[0].split("``gt``:")[1].strip()
    man["fingerprints"] = cur
    man["extended"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                       "note": "internal review of 12 October (objections): added the fingerprints of the bytes of every file in calib_gt/ "
                               "(unit in the json files, ids.json, FROZEN_CALIB.json), from the frozen files as they are; GT "
                               "not regenerated, content fingerprints unchanged; rule corrected (independence of the "
                               "rows); FROZEN_CALIB.json stays the copy of the previous manifest"}
    MANIFEST.write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(verify_calib(), indent=1), flush=True)


# ------------------------------------------------------------------------------------------ calibration views

def mesh_facts(path: Path) -> dict:
    """Properties of a single mesh: sizes, mean edge, boundary loops, degenerates, unused vertices, fingerprints."""
    import ava_view_qc as qc                          # noqa: E402  (mean_edge, n_loops: definitions of view_qc.json)
    with np.load(path) as z:
        V, F = z["V"], z["F"]
    V64 = V.astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(V64[F[:, 1]] - V64[F[:, 0]], V64[F[:, 2]] - V64[F[:, 0]]), axis=1)
    rep = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    ok_idx = bool(F.min() >= 0 and F.max() < len(V))
    return {"nv": int(len(V)), "nf": int(len(F)), "finite": bool(np.isfinite(V).all()), "index_ok": ok_idx,
            "degenerate": int(((area < 1e-12) | rep).sum()),
            "unused": int(len(V) - len(np.unique(F))) if ok_idx else -1,
            "edge": qc.mean_edge(V64, F) if ok_idx else float("nan"), "loops": qc.n_loops(F) if ok_idx else -1,
            "sha": af.mesh_sha256(path),
            "F_sha": hashlib.sha256(np.ascontiguousarray(F, dtype="<i4").tobytes()).hexdigest()}


def view_facts(kind: str, members: list[str]) -> tuple[dict, list[str]]:
    """Per-mesh facts of a view and list of problems (completeness, symlinks, content_sha256.txt, labels.json)."""
    root = ac.DATA_ROOT / kind
    probs = []
    want = {f"{v}_GTready_{t}" for v in members for t in TOPOLOGIES}
    have = {p.stem for p in (root / "npz").glob("*.npz")}
    if have != want:
        probs.append(f"{kind}: {len(want - have)} meshes missing, {len(have - want)} extra")
    listed = dict(ln.split(" ") for ln in (root / "content_sha256.txt").read_text().split("\n") if ln)
    labels = json.loads((root / "labels.json").read_text())
    if set(labels["labels"]) != want or set(labels["subjects"]) != set(members):
        probs.append(f"{kind}: labels.json different from the members")
    facts = {}
    for name in sorted(have & want):
        p = root / "npz" / f"{name}.npz"
        vid, topo = name.split("_GTready_")
        tgt = ac.DATA_ROOT / "topo" / f"ava{int(vid[2:]) - ac.ID_OFFSET:04d}_GTready_{topo}.npz"
        if not p.is_symlink() or p.resolve() != tgt.resolve():
            probs.append(f"{kind}: {name} does not point to {tgt.name}")
        f = mesh_facts(p)
        if listed.get(name) != f["sha"]:
            probs.append(f"{kind}: {name} different from content_sha256.txt")
        if labels["labels"].get(name) != vid:
            probs.append(f"{kind}: label of {name}")
        f["vid"], f["topo"] = vid, topo
        facts[name] = f
    return facts, probs


def pair_facts(root: Path, vid: str) -> dict:
    """Noisy and crop against the original of the same person (a single person, no distance between subjects)."""
    with np.load(root / "npz" / f"{vid}_GTready_original.npz") as z:
        Vo, Fo = z["V"].astype(np.float64), z["F"]
    with np.load(root / "npz" / f"{vid}_GTready_noisy.npz") as z:
        Vn, Fn = z["V"].astype(np.float64), z["F"]
    with np.load(root / "npz" / f"{vid}_GTready_crop.npz") as z:
        Vc, Fc = z["V"], z["F"]
    same_F = bool(Fn.shape == Fo.shape and (Fn == Fo).all())
    rms = float(np.sqrt(((Vn - Vo) ** 2).sum(1).mean())) if same_F else float("nan")
    crop_same = bool(Vc.shape == Vo.shape and Fc.shape == Fo.shape and (Fc == Fo).all())
    return {"noisy_same_F": same_F, "noisy_rms_mm": rms, "crop_kept_vertex_fraction": len(Vc) / len(Vo),
            "crop_identical_to_original": crop_same}


def summarize(facts: dict, pairs: dict) -> dict:
    out = {}
    for t in TOPOLOGIES:
        fs = [f for f in facts.values() if f["topo"] == t]
        out[t] = {"n": len(fs), "vertices": q3([f["nv"] for f in fs]), "faces": q3([f["nf"] for f in fs]),
                  "mean_edge_mm": q3([f["edge"] for f in fs]),
                  "boundary_loops": sorted({f["loops"] for f in fs}),
                  "non_finite": sum(not f["finite"] for f in fs), "bad_index": sum(not f["index_ok"] for f in fs),
                  "degenerate_faces": q3([f["degenerate"] for f in fs]), "unused_vertices": q3([f["unused"] for f in fs]),
                  "distinct_F": len({f["F_sha"] for f in fs})}
    out["noisy_vs_original"] = {"same_F": sum(p["noisy_same_F"] for p in pairs.values()),
                                "rms_mm": q3([p["noisy_rms_mm"] for p in pairs.values()])}
    out["crop_vs_original"] = {"identical": sum(p["crop_identical_to_original"] for p in pairs.values()),
                               "kept_vertex_fraction": q3([p["crop_kept_vertex_fraction"] for p in pairs.values()])}
    return out


def stage_views() -> None:
    t0 = time.time()
    af.verify_frozen()
    probs = []
    sp = ac.split()
    git_split = json.loads((ac.SUMMARY_DIR / "split.json").read_text())
    data_split = json.loads((ac.GT_DIR / "split.json").read_text())
    split_ok = all(s["calibration"] == sp["calibration"] and s["evaluation"] == sp["evaluation"]
                   for s in (git_split, data_split))
    if not split_ok:
        probs.append("split.json different from ac.split()")
    calib, evalv = git_split["calibration_view_ids"], git_split["evaluation_view_ids"]
    if len(calib) != ac.N_CALIB or len(evalv) != 256 - ac.N_CALIB or set(calib) & set(evalv) or \
            len(set(calib) | set(evalv)) != 256:
        probs.append("split: not 56 + 200 disjoint out of 256")

    facts, pairs, summ = {}, {}, {}
    for kind, members in (("calib_view", calib), ("eval_view", evalv)):
        facts[kind], pr = view_facts(kind, members)
        probs += pr
        pairs[kind] = {v: pair_facts(ac.DATA_ROOT / kind, v) for v in members}
        summ[kind] = summarize(facts[kind], pairs[kind])
    root = ac.DATA_ROOT / "calib_view"
    if list(root.glob("gt_*")):
        probs.append("calib_view contains a GT")
    if not (root / "CALIBRATION_DO_NOT_EVALUATE.txt").exists():
        probs.append("calib_view without CALIBRATION_DO_NOT_EVALUATE.txt")
    with np.load(ac.DATA_ROOT / "scale" / "calib_view.npz") as z:
        if sorted(str(s) for s in z["names"]) != sorted(f"{n}.npz" for n in facts["calib_view"]) or \
                not (np.isfinite(z["area_mm2"]).all() and (z["area_mm2"] > 0).all()):
            probs.append("calib_view scale table inconsistent with the view")

    # consistency with the evaluated views, per topology
    cmp = {}
    for t in TOPOLOGIES:
        c, e = summ["calib_view"][t], summ["eval_view"][t]
        cmp[t] = {"loops_equal": c["boundary_loops"] == e["boundary_loops"],
                  **{f"{k}_median_rel_diff": c[k]["median"] / e[k]["median"] - 1.0
                     for k in ("vertices", "faces", "mean_edge_mm")}}
        if c["n"] != ac.N_CALIB or c["non_finite"] or c["bad_index"]:
            probs.append(f"calib_view {t}: {c['n']} meshes, {c['non_finite']} non-finite, {c['bad_index']} wrong indices")
        if not cmp[t]["loops_equal"]:
            probs.append(f"calib_view {t}: boundary loops {c['boundary_loops']} against {e['boundary_loops']}")
    for t in SHARED_F:
        shared = {f["F_sha"] for k in facts for f in facts[k].values() if f["topo"] == t}
        cmp[t]["same_F_all_256"] = len(shared) == 1
        if len(shared) != 1:
            probs.append(f"{t}: {len(shared)} different triangulations across the 256 persons")
    for kind in pairs:
        if summ[kind]["noisy_vs_original"]["same_F"] != len(pairs[kind]) or summ[kind]["crop_vs_original"]["identical"]:
            probs.append(f"{kind}: noisy with triangles different from the original or crop identical to the original")

    out = {"definition": __doc__.split("``views``:")[1].split("Output:")[0].strip(),
           "verified_frozen": True, "split": {"n_calibration": len(calib), "n_evaluation": len(evalv),
                                              "split_json_equals_rule": split_ok},
           "views": summ, "calib_vs_eval": cmp, "problems": probs, "ok": not probs,
           "seconds": round(time.time() - t0)}
    VIEW_CHECK.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"ok": out["ok"], "problems": probs, "calib_vs_eval": cmp}, indent=1), flush=True)
    if probs:
        raise SystemExit(f"[ava-calib] calibration views: {len(probs)} problems")
    print(f"[ava-calib] calibration views complete and consistent ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("gt", "views", "verify", "extend"))
    p.add_argument("--dry-run", action="store_true", help="gt: checks and fingerprints without writing anything")
    a = p.parse_args()
    if a.stage == "gt":
        stage_gt(a.dry_run)
    elif a.stage == "views":
        stage_views()
    elif a.stage == "extend":
        stage_extend()
    else:
        af.verify_frozen()
        print(f"[ava-calib] supplementary: {len(af.verify_frozen_supp())} files equal", flush=True)
        print(json.dumps(verify_calib(), indent=1))
        print("[ava-calib] fingerprints equal to the frozen ones (freeze data and calibration GT)")


if __name__ == "__main__":
    main()

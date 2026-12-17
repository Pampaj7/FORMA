#!/usr/bin/env python3
"""EXTERNAL identity criterion on FaMoS TEST: AUC = P(d same person < d different people), no GT in the criterion.
POST HOC, descriptive (request of 11/11/2026). Rules in ``PROTOCOL.md`` (commit <commit>, before the numbers).

    experiments/outlineB/run_o3d.sh -u experiments/runs/evidence/posthoc/ident_external/ie.py fits --workers 64   (vB fits on P)
    experiments/outlineB/run_o3d.sh -u experiments/runs/evidence/posthoc/ident_external/ie.py icp --workers 64    (ICP on P)
    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/ident_external/ie.py eval             (AUC and outputs)
    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/ident_external/ie.py report           (table.md and rows.tex
        from results.json, without recomputing)
    (ie.sbatch, IE_STEP = fits | icp | eval | report)

Sets: P = the 418 near-neutral scans of ``test_view`` (all pairs), E = the 150 of ``external_famos_id``.
Implementations imported without changes: ``rv_ext._fit`` (vB fit, free expression: alias view of ``famos`` outside
``bp.NEUTRAL_VIEWS``), ``blmm.pair_metrics`` / ``blmm_pairs.run_items`` (ICP, the rule of ``ei.icp``),
``fact_paired.distances`` (FORMA), ``ma.comp_rows`` (composed ICP), ``ma_fits.canonical`` (fits: "comp" and "dp"),
``cgt.Canon`` (FR / SR on the registrations, as ``cgt.all_gts(real=True)``), ``famos_eval.weighted_auc`` /
``bootstrap_counts`` with the weights of ``ei.evaluate``. New data in ``datasets/FAMOS/ident_external`` (not included).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
sys.path.insert(0, str(REPO / "experiments/retrieve_verify"))
import rv_ext as rx  # noqa: E402  (read only; puts ei, fact_paired, baselines_param, mm_agreement on the path)

ei = rx.ei
fc = ei.fc
EV = REPO / "experiments/runs/evidence"
DATA = REPO / "datasets/FAMOS/ident_external"
SEED, N_BOOT = 20261011, 1000
ALIAS = "famos_ie"                      # alias view of famos: same domain and patches, branch free=True of the fits
C3F = EV / "trainer_v3/ablations/c3f_eval/famos"
# key: (label, tag of the test_view latents, folder of results.json and recognition.csv, distances of E or None)
FORMA = {"compact": ("FORMA-Compact", "v3factorizede072", C3F, "factorized_s1234"),
         "open": ("FORMA-Open", "v3factorizedmassopene230", C3F, "massive_open"),
         "dgcnn_open": ("FORMA-DGCNN-Open", "v3factorizedreleaseopendgcnngeome230", EV / "dgcnn_open/famos", None),
         "full": ("FORMA-Full", "v3factorizedmassmaine330", C3F, "massive_main")}
REF = "per-capture FLAME registration (FR/SR formula)"
ROWS = {"icp": "Rigid ICP + Chamfer", "icp_comp": "Rigid ICP + composition", "gnm": "GNM fit vB",
        "flame2023": "FLAME 2023 fit vB", **{k: v[0] for k, v in FORMA.items()}, "ref": REF}
TEX = {"icp": "Rigid ICP + Chamfer", "icp_comp": "Rigid ICP, composed", "gnm": "GNM fit$^\\dagger$",
       "flame2023": "FLAME 2023 fit$^\\dagger$", "compact": "FORMA-Compact", "open": "FORMA-Open",
       "dgcnn_open": "FORMA-DGCNN-Open", "full": "FORMA-Full$^{\\mathrm{in}}$", "ref": REF}
READ = ("form", "shape")
DEC = {"P": 4, "E": 3}                  # P at 4 decimals: at 3 almost every cell would be 1.000 [1.000, 1.000]
TOL = {"c1": 1e-12, "c2": 1e-9, "c3_mm": 1e-6, "c4": 1e-6, "c5": 1e-12, "c5_reg_mm": 1e-3}


def write_json(path: Path, obj) -> None:
    ei.atomic_json(path, {**obj, **ei.stamp()})


def nn_rows() -> list[dict]:
    """Rows of the manifest of P (scan, nearneutral), in the order of the manifest."""
    import blmm
    return [r for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "nearneutral"]


def labels(subj: list) -> np.ndarray:
    """Index of the subject in alphabetical order (the order of the bootstrap counts)."""
    s = sorted(set(subj))
    return np.asarray([s.index(x) for x in subj])


# ---------------------------------------------------------------------------------------- fits on P

def step_fits(a) -> None:
    """vB fits of GNM and FLAME 2023 on the 418 patches of P with ``rv_ext._fit`` (free expression); C4: the first 3 patches of
    E redone with the same function against ``external_id/eval/fits``."""
    import blmm
    import bp
    import bp_fit_e1 as e1
    blmm.VIEWS[ALIAS] = dict(blmm.VIEWS["famos"])
    if ALIAS in bp.NEUTRAL_VIEWS:
        raise SystemExit("alias view among the neutral ones")
    prm = blmm.params()
    e1._C["prm"] = prm
    rows = nn_rows()
    it = [(r["view_id"], r["seq"], blmm.VIEWS["famos"]["dir"] / f"{r['name']}.npz") for r in rows]
    ev = ei.inject_view(rx.S)
    ite = ei.items(rx.S)[:3]
    for m in bp.MODELS:
        t0 = time.time()
        with np.load(bp.out_dir("famos", m) / "fit.npz") as z:
            reg = np.asarray(z["region_vertices"])
        res = {}
        for v, items in ((ALIAS, it), (ev, ite)):
            rx._C.update(view=v, ctx=bp.context(v, m, reg, prm))
            with mp.get_context("fork").Pool(a.workers) as pool:
                res[v] = pool.map(rx._fit, items, chunksize=1)
        B = np.stack([r[0] for r in res[ALIAS]])
        failed = [f"{k}|{r[2]}" for k, r in enumerate(res[ALIAS]) if r[2]]
        ei.atomic_savez(DATA / "fits" / f"{m}.npz", names=np.asarray([r["name"] for r in rows]), vb_beta=B,
                        rms_mm=np.asarray([r[1] for r in res[ALIAS]]), seconds=np.asarray([r[3] for r in res[ALIAS]]),
                        failed=np.asarray(failed, dtype="U300"), region_vertices=reg, free_expr=True,
                        loop=json.dumps(bp.LOOP[m]))
        with np.load(ei.DATA / rx.S / "fits" / f"{m}.npz") as z:
            if list(z["names"][:3].astype(str)) != [p.stem for _, _, p in ite]:
                raise SystemExit("C4: different meshes")
            ref = np.asarray(z["vb_beta"][:3], np.float64)
        Be = np.stack([r[0] for r in res[ev]])
        md = ei.maxdiff(Be, ref)
        ctl = {"modello": m, "mesh": len(it), "fallite": len(failed), "motivi_indici": failed,
               "expression_libera": ALIAS not in bp.NEUTRAL_VIEWS, "loop": bp.LOOP[m], "regione_vertici": int(len(reg)),
               "rms_mm_mediana": float(np.nanmedian([r[1] for r in res[ALIAS]])),
               "s_per_mesh_mediana": float(np.median([r[3] for r in res[ALIAS]])),
               "s_cpu_totale": float(np.sum([r[3] for r in res[ALIAS]])),
               "C4_vb_beta_E_prime3": md, "C4_tol": TOL["c4"],
               "C4_ok": bool(md["nan"] == 0 and md["max_abs"] <= TOL["c4"]), "secondi": time.time() - t0}
        write_json(THIS / "controls" / f"fits_{m}.json", ctl)
        print(f"[ie] fits {m}: {json.dumps({k: v for k, v in ctl.items() if k != 'motivi_indici'})}", flush=True)


# ----------------------------------------------------------------------------------------- ICP on P

def check_icp_nn(mode: str, prm: dict, n: int = 12) -> dict:
    """C3: ``ei.check_icp`` with the first n near-neutral scans instead of the peak ones (same rule and same reference)."""
    import blmm
    import blmm_pairs as bpp
    rows, gal = bpp.famos_gallery()
    names = [r["name"] for r in rows]
    q = [k for k, r in enumerate(rows) if r["kind"] == "scan" and r["role"] == "nearneutral"][:n]
    gs = [g for g in gal if rows[g]["kind"] == "scan"]
    C = {names[k]: blmm.work_coords("famos", mode, blmm.VIEWS["famos"]["dir"] / f"{names[k]}.npz", prm)
         for k in set(q) | set(gs)}
    got = [blmm.pair_metrics(C[names[a]], C[names[g]], blmm.mesh_seed(names[a], names[g]), mode, "fast")
           ["rigid_icp_chamfer"] * blmm.unit("famos", mode, prm) for a in q for g in gs]
    with np.load(blmm.OUT_ROOT / "famos" / mode / "fast_0of1.npz") as z:
        col = {str(x): c for c, x in enumerate(z["gallery"])}
        pos = {int(r): k for k, r in enumerate(z["rows"])}
        ref = [z["rigid_icp_chamfer"][pos[a], col[names[g]]] for a in q for g in gs]
    return ei.maxdiff(got, ref)


def step_icp(a) -> None:
    """ICP + Chamfer in mm and cs on all the pairs i < j of P (rule of ``ei.icp``: X = smaller index, seed
    ``blmm.mesh_seed`` of the names, view ``famos``)."""
    import blmm
    import blmm_pairs as bpp
    prm = blmm.params()
    rows = nn_rows()
    names = [r["name"] for r in rows]
    iu, ju = ei.pairs(len(names))
    out, ck, nerr = {}, {}, {}
    for mode in ("mm", "cs"):
        t0 = time.time()
        bpp._C.clear()
        for nm in names:
            bpp._C[nm] = blmm.work_coords("famos", mode, blmm.VIEWS["famos"]["dir"] / f"{nm}.npz", prm)
        task = [(names[i], names[j], blmm.mesh_seed(names[i], names[j])) for i, j in zip(iu, ju)]
        with mp.get_context("fork").Pool(a.workers) as pool:
            vals, sec, errors = bpp.run_items(pool, task, mode, "fast", 16)
        out[mode] = vals["rigid_icp_chamfer"] * blmm.unit("famos", mode, prm)
        nerr[mode] = {"n": len(errors), "first": errors[:5], "s_per_pair_median": float(np.median(sec)),
                      "s_cpu_totale": float(np.sum(sec)), "secondi": time.time() - t0}
        ck[f"C3_{mode}"] = check_icp_nn(mode, prm)
        print(f"[ie] icp {mode}: {len(task)} pairs in {time.time() - t0:.0f}s, failed {len(errors)}", flush=True)
    ei.atomic_savez(DATA / "dist" / "icp.npz", names=np.asarray(names), i=iu, j=ju, D_mm=out["mm"], D_cs=out["cs"])
    ok = all(c["nan"] == 0 and c["max_abs"] <= TOL["c3_mm"] for c in ck.values())
    write_json(THIS / "controls" / "icp.json", {"n_meshes": len(names), "n_pairs": len(iu), "errors": nerr, **ck,
                                                "C3_tol_mm": TOL["c3_mm"], "C3_ok": ok})


# ------------------------------------------------------------------------------------------ columns

def forma_meta(key: str) -> dict:
    """calibrated c and checkpoint of the calibration; checkpoint of the test_view latents (results.json)."""
    _, tag, rdir, _ = FORMA[key]
    if key == "compact":
        r = next(x for x in csv.DictReader(open(EV / "trainer_v3/factorized_calibration.csv")) if x["key"] == "factorized_s1234")
        c, ck = float(r["c_median"]), r["checkpoint"]
    elif key == "dgcnn_open":
        sys.path.append(str(REPO / "experiments/point_variants/dgcnn"))
        import ava_embed as ae
        j = json.loads(ae.calib_path(1234, True).read_text())
        c, ck = float(j["c_median"]), j["checkpoint"]
    else:
        j = json.loads((EV / "massive_eval/calib" / f"{key.replace('full', 'main')}.json").read_text())
        c, ck = float(j["c_median"]), j["checkpoint"]
    res = json.loads((rdir / tag / "results.json").read_text())
    abs_ = lambda p: (Path(p) if Path(p).is_absolute() else REPO / p).resolve()  # noqa: E731
    lat = (rdir / tag / f"latent_{tag}full_test_view.npz") if key == "dgcnn_open" else \
        (fc.OUT_ROOT / "eval/embeddings" / f"latent_{tag}full_test_view.npz")
    return {"c": c, "ckpt": abs_(ck), "ckpt_latenti_uguale": abs_(res["checkpoint"]) == abs_(ck), "lat": lat,
            "rdir": rdir / tag, "tag": tag}


def latents(path: Path, names: list) -> np.ndarray:
    with np.load(path) as z:
        miss = [n for n in names if n not in z.files]
        if miss:
            raise SystemExit(f"{path.name}: {len(miss)} meshes missing")
        return np.stack([np.asarray(z[n], np.float64) for n in names])


def references(cn, V: np.ndarray) -> dict:
    """FR and SR (n, n) from the FLAME registrations in mm (5023 vertices): the chain of ``cgt.all_gts(real=True)``."""
    rob = cn.rigid_robust(cn.to_F("famos", cn.sp.map("flame", V)))
    return {"form": cn.distances(rob["a"]), "shape": cn.distances(cn.shape_S(rob["a"]))}


def columns(st: str, cn, kc: dict, meta: dict, ck: dict) -> tuple[dict, np.ndarray]:
    """{(row, reading): distances on the pairs i < j} of the set ``st`` (P or E) and the labels of the subjects."""
    import blmm
    import fact_paired as fp
    import ma
    import ma_fits as mf
    prm = blmm.params()
    cs_ref = float(prm["domains"]["famos"]["cs_ref"])
    k_icp = fp.calibration_bl()["icp_cs"]
    if st == "P":
        rows = nn_rows()
        names = [r["name"] for r in rows]
        subj = [r["view_id"] for r in rows]
        paths = [blmm.VIEWS["famos"]["dir"] / f"{n}.npz" for n in names]
        regs = [fc.reg_path(r["subject"], r["seq"], int(r["frame"])) for r in rows]
        S_est = np.asarray([blmm.scalars_of("famos")[blmm.rel(p)]["cs"] for p in paths])
        dist = lambda m: DATA / "dist" / f"{m}.npz"  # noqa: E731
        fits = lambda m: DATA / "fits" / f"{m}.npz"  # noqa: E731
    else:
        it = ei.items(rx.S)
        names = [p.stem for _, _, p in it]
        subj = [v for v, _, _ in it]
        sp = json.loads(ei.spec_path(rx.S).read_text())
        inv = {fc.view_id(x): x for x in sp["famos_subjects"]}
        regs = [fc.reg_path(inv[v], t, int(sp["frames"][v][t])) for v, t, _ in it]
        sc = ei.scalars(rx.S)
        S_est = np.asarray([sc[blmm.rel(p)]["cs"] for _, _, p in it])
        dist = lambda m: ei.dist_path(rx.S, m)  # noqa: E731
        fits = lambda m: ei.DATA / rx.S / "fits" / f"{m}.npz"  # noqa: E731
    n = len(names)
    iu, ju = ei.pairs(n)

    def load(path: Path, keys: tuple) -> list:
        with np.load(path) as z:
            if list(z["names"].astype(str)) != names or ("i" in z.files and not (
                    np.array_equal(z["i"], iu) and np.array_equal(z["j"], ju))):
                raise SystemExit(f"{st}: {path.name} with different meshes or pairs")
            return [np.asarray(z[k], np.float64) for k in keys]

    C = {}
    C[("icp", "form")], C[("icp", "shape")] = load(dist("icp"), ("D_mm", "D_cs"))
    C[("icp_comp", "form")] = ma.comp_rows(S_est[iu], S_est[ju], C[("icp", "shape")], k_icp, cs_ref)
    C[("icp_comp", "shape")] = C[("icp", "shape")]
    for m in rx.FITS:
        beta, used = load(fits(m), ("vb_beta", "region_vertices"))
        can = mf.canonical(cn, mf.full_model(m), beta, used.astype(np.int64), kc[m]["k_canonica"])
        C[(m, "form")], C[(m, "shape")] = can["comp"][iu, ju], can["dp"][iu, ju]
        ck[f"{st}|canonica|{m}"] = {**can["ctrl"], "mesh_senza_fit": int((~np.isfinite(beta).all(1)).sum())}
    for key, (_, _, _, emeth) in FORMA.items():
        md = meta[key]
        if st == "P":
            Z = latents(md["lat"], names)
            d = fp.distances(Z, iu, ju, md["ckpt"], (md["c"], md["c"]))
            C[(key, "form")], C[(key, "shape")] = d["form_cal"], d["shape"]
            ck[f"P|{key}|latenti"] = {"dim": int(Z.shape[1]), "finiti": bool(np.isfinite(Z).all())}
        elif emeth:
            C[(key, "form")], C[(key, "shape")] = load(dist(emeth), ("D_form_cal", "D_shape"))
        else:                                             # DGCNN-Open: latents of the 150 (as rdo.py)
            sys.path.append(str(REPO / "experiments/point_variants/dgcnn"))
            import ava_embed as ae
            e = json.loads((ae.OPEN_BASE / "famos_id" / "embed_dgcnnopen_s1234.json").read_text())
            if not e["ok"] or Path(e["checkpoint"]).resolve() != md["ckpt"]:
                raise SystemExit("DGCNN-Open E: embeddings not validated or of another checkpoint")
            (Z,) = load(ae.OPEN_BASE / "famos_id" / "dgcnnopen_s1234.npz", ("Z",))
            d = fp.distances(Z, iu, ju, md["ckpt"], (md["c"], md["c"]))
            C[(key, "form")], C[(key, "shape")] = d["form_cal"], d["shape"]
    miss = [str(p) for p in regs if not p.exists()]
    if miss:
        raise SystemExit(f"{st}: {len(miss)} registrations missing")
    V = np.stack([fc.read_reg(p) for p in regs]).astype(np.float64) * 1000.0
    R = references(cn, V)
    C[("ref", "form")], C[("ref", "shape")] = R["form"][iu, ju], R["shape"][iu, ju]
    ck[f"{st}|registrazioni"] = {"n": len(regs), "presenti": len(regs) - len(miss)}
    if st == "P":
        ck["P|registrazioni_vs_salvate"] = reg_overlap(rows, V)
    ei.atomic_savez(DATA / "dist" / f"columns_{st}.npz", names=np.asarray(names), i=iu, j=ju,
                    **{f"{r}|{l}": v for (r, l), v in C.items()})
    return C, labels(subj)


def reg_overlap(rows: list, V: np.ndarray) -> dict:
    """Frames of P among those saved by famos_subsample (vertices, check of the units) and among the first ones of E12."""
    by = {}
    for k, r in enumerate(rows):
        by.setdefault(r["subject"], []).append((k, f"{r['seq']}.{int(r['frame']):06d}"))
    n_saved, n_first, worst = 0, 0, 0.0
    for s, ks in by.items():
        with np.load(fc.TEST_DIR / f"{s}.npz") as z:
            key = {f"{q}.{int(f):06d}": i for i, (q, f) in enumerate(zip(z["seq"].astype(str), z["frame"]))}
            first = {str(x) for x in z["first_frames"]}
            for k, w in ks:
                n_first += w in first
                if w in key:
                    n_saved += 1
                    worst = max(worst, float(np.abs(z["V"][key[w]].astype(np.float64) - V[k]).max()))
    return {"catture": len(rows), "fra_le_salvate": n_saved, "fra_i_primi_fotogrammi_E12": n_first,
            "max_abs_mm": worst if n_saved else None, "tol_mm": TOL["c5_reg_mm"],
            "ok": bool(n_saved == 0 or worst <= TOL["c5_reg_mm"])}


# ------------------------------------------------------------------------------------------ metrics

def counts_of(ns: int, seed: int) -> np.ndarray:
    import famos_eval as fe
    return np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, N_BOOT, seed)])


def auc_reps(d: np.ndarray, subj: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """AUC per replicate (0 = point) with the weights of ``ei.evaluate``: c_s same person, c_a c_b different people;
    NaN if the replicate has fewer than 2 distinct identities; non-finite = +inf."""
    import famos_eval as fe
    iu, ju = ei.pairs(len(subj))
    a, b = subj[iu], subj[ju]
    gen = a == b
    sc = -np.where(np.isfinite(d), d, np.inf)
    out = np.full(len(counts), np.nan)
    for k, c in enumerate(counts):
        if (c > 0).sum() >= 2:
            out[k] = fe.weighted_auc(sc, gen, np.where(gen, c[a], c[a] * c[b]).astype(np.float64))
    return out


def ci(x: np.ndarray) -> list:
    return [float(v) for v in np.nanpercentile(x[1:], [2.5, 97.5])]


def c1(C: dict, subj: np.ndarray) -> dict:
    """C1: AUC of E with seed 1234 against the rows already written (value and CI)."""
    cnt = counts_of(len(set(subj)), 1234)

    def rows(p):
        return list(enumerate(csv.DictReader(open(p, newline="")), 2))

    want = {}
    for p, col in ((EV / "external_famos_id/metrics.csv", {"icp|mm": ("icp", "form"), "icp|cs": ("icp", "shape"),
                                                          "factorized_s1234|form_cal": ("compact", "form"),
                                                          "factorized_s1234|shape": ("compact", "shape")}),
                   (EV / "massive_eval/famos_id/metrics.csv", {f"massive_{x}|{r}": (k, l) for x, k in
                                                               (("open", "open"), ("main", "full"))
                                                               for r, l in (("form_cal", "form"), ("shape", "shape"))})):
        for i, r in rows(p):
            if r["metrica"] == "AUC" and r["colonna"] in col:
                want[col[r["colonna"]]] = (f"{p.relative_to(REPO)}:{i}", float(r["valore"]), float(r["ic_lo"]),
                                           float(r["ic_hi"]))
    p = EV / "dgcnn_open/famos_id/size_s1234_s2345.csv"
    for i, r in rows(p):
        if r["modello"] == "dgcnnopen_s1234" and r["lettura_d_F"] == "c cal." and r["metrica"] == "AUC":
            want[("dgcnn_open", "form")] = (f"{p.relative_to(REPO)}:{i}", float(r["con"]), float(r["with_lo"]), float(r["with_hi"]))
            want[("dgcnn_open", "shape")] = (f"{p.relative_to(REPO)}:{i}", float(r["senza"]), float(r["without_lo"]),
                                             float(r["without_hi"]))
    fcj = json.loads((EV / "posthoc/famos_composed/results.json").read_text())["risultati"]
    for m, key in (("icp", "icp_comp"), ("gnm", "gnm"), ("flame2023", "flame2023")):
        a = fcj[m]["composta"]["AUC"]
        want[(key, "form")] = ("experiments/runs/evidence/posthoc/famos_composed/results.json", a["valore"], *a["ic"])
    out = {}
    for key, (src, v, lo, hi) in want.items():
        x = auc_reps(C[key], subj, cnt)
        got = [float(x[0]), *ci(x)]
        out["|".join(key)] = {"fonte": src, "expected": [v, lo, hi], "rifatto": got,
                              "max_abs": float(max(abs(g - w) for g, w in zip(got, (v, lo, hi))))}
    n_want = 13                    # sec. 5, C1: ICP mm and cs, 3 FORMA x 2 readings, DGCNN-Open x 2, 3 composed
    return {"celle": out, "tol": TOL["c1"], "attese": n_want, "trovate": len(out),
            "ok": len(out) == n_want and all(c["max_abs"] <= TOL["c1"] for c in out.values())}


def c2(meta: dict) -> dict:
    """C2: block "scan nearneutral -> scan" (uncalibrated d_F and d_P) of every FORMA against its recognition.csv."""
    import famos_eval as fe
    import fact_paired as fp
    rows = fe.read_manifest()
    with np.load(fc.VIEW_DIR / "gt_matrix.npz") as z:
        ids = [str(x) for x in z["names"]]
    s2i = {s: k for k, s in enumerate(ids)}
    subj = np.asarray([s2i[r["view_id"]] for r in rows])
    kind, role = np.asarray([r["kind"] for r in rows]), np.asarray([r["role"] for r in rows])
    g = np.flatnonzero((kind == "scan") & (role == "gallery"))
    g = g[np.argsort(subj[g])]
    q = np.flatnonzero((kind == "scan") & (role == "nearneutral"))
    counts = fe.bootstrap_counts(len(ids), 1000, 1234)
    names = [r["name"] for r in rows]
    out = {}
    for key, md in meta.items():
        Z = latents(md["lat"], names)
        ii, jj = np.repeat(q, len(g)), np.tile(g, len(q))
        d = fp.distances(Z, ii, jj, md["ckpt"])
        ref = {r["method"]: r for r in csv.DictReader(open(md["rdir"] / "recognition.csv"))
               if r["block"] == "scan nearneutral -> scan"}
        for rd in ("form", "shape"):
            v = fe.recognition(d[rd].reshape(len(q), len(g)), np.arange(len(q)), subj[q], np.arange(len(ids)), counts)
            r = ref[f"{md['tag']}full_{rd}"]
            diff = max(abs(float(x) - float(r[k])) for met in ("rank1", "auc")
                       for x, k in zip((v[met][0], *fe.ci(np.asarray(v[met]))), (met, f"{met}_ci_low", f"{met}_ci_high")))
            out[f"{key}|{rd}"] = {"auc": float(v["auc"][0]), "rank1": float(v["rank1"][0]), "max_abs": float(diff)}
    return {"celle": out, "tol": TOL["c2"], "ok": all(c["max_abs"] <= TOL["c2"] for c in out.values()),
            "checkpoint_latenti_uguale_calibration": {k: m["ckpt_latenti_uguale"] for k, m in meta.items()}}


def c5(cn) -> dict:
    """C5: FR and SR of E12 on the first frames of TEST (robust rigid alignment on the 95 people, as gt.py), AUC seed 1234."""
    import cgt
    cap = cgt.famos_captures(cn)
    rob = cn.rigid_robust(cn.to_F("famos", cap["P"]))
    m = cap["split"] == "test"
    D = {"F": cn.distances(rob["a"])[np.ix_(m, m)], "S": cn.distances(cn.shape_S(rob["a"]))[np.ix_(m, m)]}
    subj = labels(list(cap["person"][m]))
    iu, ju = ei.pairs(len(subj))
    cnt = counts_of(len(set(subj)), 1234)
    ref = {r["gt"]: r for r in csv.DictReader(open(EV / "e12/ident.csv"))
           if r["set"] == "famos15_test_first" and r["metric"] == "auc"}
    out = {}
    for g, M in D.items():
        x = auc_reps(M[iu, ju], subj, cnt)
        got = [float(x[0]), *ci(x)]
        want = [float(ref[g][k]) for k in ("point", "ci_low", "ci_high")]
        out[g] = {"rifatto": got, "expected": want, "max_abs": float(max(abs(a - b) for a, b in zip(got, want))),
                  "catture": int(m.sum())}
    return {"celle": out, "tol": TOL["c5"], "ok": all(c["max_abs"] <= TOL["c5"] for c in out.values())}


# ------------------------------------------------------------------------------------------ eval

def fmt(st: str, v: float) -> str:
    return f"{v:.{DEC[st]}f}"


def step_eval(_a) -> None:
    import ma_fits  # noqa: F401  (puts v3_work/canonical_gt on the path)
    import cgt
    import fact_paired as fp
    t0 = time.time()
    print(f"[ie] eval: start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    kc = json.loads(rx.KJSON.read_text())
    cn = cgt.Canon()
    meta = {k: forma_meta(k) for k in FORMA}
    ck = {"C2": c2(meta), "C5": c5(cn)}
    for f in ("icp", "fits_gnm", "fits_flame2023"):
        ck[f"controllo_{f}"] = json.loads((THIS / "controls" / f"{f}.json").read_text())
    res, sets = {}, {}
    for st in ("P", "E"):
        C, subj = columns(st, cn, kc, meta, ck)
        if st == "E":
            ck["C1"] = c1(C, subj)
        iu, ju = ei.pairs(len(subj))
        gen = subj[iu] == subj[ju]
        sets[st] = {"n_persone": int(len(set(subj))), "n_catture": int(len(subj)), "n_coppie": int(len(iu)),
                    "n_same_person": int(gen.sum()), "n_persone_different": int((~gen).sum())}
        cnt = counts_of(len(set(subj)), SEED)
        res[st] = {}
        for (r, l), d in C.items():
            x = auc_reps(d, subj, cnt)
            res[st].setdefault(r, {})[l] = {"valore": float(x[0]), "ic": ci(x), "replicates_excluded": int(np.isnan(x[1:]).sum()),
                                            "coppie_non_finite": int((~np.isfinite(d)).sum())}
            print(f"[ie] {st} {r}|{l}: {x[0]:.4f} [{ci(x)[0]:.4f}, {ci(x)[1]:.4f}]", flush=True)
    sha = __import__("hashlib").sha256((THIS / "PROTOCOL.md").read_bytes()).hexdigest()
    gates = {k: ck[k]["ok"] for k in ("C1", "C2", "C5")}
    gates.update(C3=ck["controllo_icp"]["C3_ok"], C4={m: ck[f"controllo_fits_{m}"]["C4_ok"] for m in rx.FITS})
    write_json(THIS / "results.json", {
        "note": ("POST HOC, descriptive. External identity criterion: AUC = P(d same person < d different people), "
                 "ties 1/2, 95% percentile CI on 1000 replicates per identity (seed 20261011; weights c_s and c_a c_b). "
                 "P = 418 near-neutral scans of FaMoS TEST (primary, saturation expected), E = 150 expressive (secondary); "
                 "same session. FORMA-Full in-domain FaMoS."),
        "protocol": {"file": "PROTOCOL.md", "commit": "<commit>", "sha256": sha,
                       "sha256_uguale_al_file": sha == (THIS / "PROTOCOL.sha256").read_text().split()[0]},
        "insiemi": sets, "risultati": res, "controlli_ok": gates,
        "parametri": {"seme": SEED, "replicates": N_BOOT, "k_icp_cs": fp.calibration_bl()["icp_cs"],
                      "k_canonica": {m: kc[m]["k_canonica"] for m in rx.FITS}, "c": {k: m["c"] for k, m in meta.items()}},
        "controlli": ck, "secondi": time.time() - t0})
    write_tables(res, sets)
    print(f"[ie] eval: done in {time.time() - t0:.0f}s; checks {json.dumps(gates)}", flush=True)


def write_tables(res: dict, sets: dict) -> None:
    def cell(st, r, l):
        x = res[st][r][l]
        note = "[^cs]" if (r, l) == ("icp_comp", "shape") else ""
        return f"{fmt(st, x['valore'])} [{fmt(st, x['ic'][0])}, {fmt(st, x['ic'][1])}]{note}"

    def tex(st, r, l):
        x = res[st][r][l]
        return f"\\ci{{{fmt(st, x['valore'])}}}{{{fmt(st, x['ic'][0])}}}{{{fmt(st, x['ic'][1])}}}"

    P, E = sets["P"], sets["E"]
    L = ["# External identity criterion on FaMoS TEST (post hoc, descriptive)", "",
         "Generated by `ie.py eval` / `ie.py report` (rules in `PROTOCOL.md`, committed before the numbers). AUC = P(d "
         "same person < d different people), ties 1/2; value [95% CI], 1000 bootstrap replicates per identity "
         "(seed 20261011). Captures from different sequences of the same session. No GT in the criterion: the FR/SR row is "
         "a comparison.", "",
         f"- P, near-neutral (primary; saturated, non-discriminative): {P['n_persone']} people, {P['n_catture']} "
         f"captures, {P['n_coppie']} pairs ({P['n_same_person']} same person, {P['n_persone_different']} different "
         f"people). Values at 4 decimals; identity bootstrap, {P['n_persone']} clusters (percentile CIs may under-cover).",
         f"- E, expressive (secondary): {E['n_persone']} people, {E['n_catture']} captures, {E['n_coppie']} pairs "
         f"({E['n_same_person']} same person, {E['n_persone_different']} different people). Values at 3 decimals.", "",
         "| method | P form | P shape | E form | E shape |", "|---|---|---|---|---|"]
    for r, lab in ROWS.items():
        lab += "[^ref]" if r == "ref" else ""
        L.append(f"| {lab} | " + " | ".join(cell(st, r, l) for st in ("P", "E") for l in READ) + " |")
    L += ["", "form: in mm with size (ICP D_mm; composed ICP with k = 1.708; fits: canonical composition with k_can; "
          "FORMA: d_F with the calibrated c of the model; FR). shape: size-normalized (ICP D_cs, also for the composed "
          "row; fits: canonical d_P; FORMA: d_P; SR). Non-finite pairs and checks: `results.json`.", "",
          "Dependencies on FLAME and on the domain:",
          "- P: the crop landmarks come from the FLAME registration of the same frame; the near-neutral frame "
          "is chosen with expr_mm, computed on the registrations. The criterion uses only the identity labels.",
          "- Captures from different sequences of the same session.",
          "- FORMA-Full: in-domain FaMoS (subjects of FaMoS TRAIN in training).",
          "- FORMA-Open and FORMA-DGCNN-Open: FLAME 2023 (Open) among the generators (near-domain).",
          "- Fits (GNM, FLAME 2023): the fit region was voted on the gallery scans of the same subjects.", "",
          "[^cs]: Rigid ICP + composition, shape: coincides with Rigid ICP shape (D_cs) by definition.",
          f"[^ref]: {REF}: distance between the FLAME registrations of the single captures, expression included. The FR/SR "
          "references of the paper use one neutral geometry per identity and meet the criterion by construction (AUC 1, "
          "tautological).", ""]
    (THIS / "table.md").write_text("\n".join(L))
    T = ["% post hoc, descriptive. External identity criterion on FaMoS TEST: AUC = P(d same person < d different "
         "people), ties 1/2, 95% intervals from 1000 identity-bootstrap replicates (seed 20261011).",
         f"% columns: method & near-neutral form & near-neutral shape & expressive form & expressive shape "
         f"({P['n_persone']} subjects; {P['n_catture']} / {E['n_catture']} captures; {P['n_coppie']} / {E['n_coppie']} "
         f"pairs, {P['n_same_person']} / {E['n_same_person']} same-person). Captures from different sequences of "
         "the same session.",
         f"% near-neutral (4 decimals): saturated, non-discriminative; identity bootstrap, {P['n_persone']} clusters "
         "(percentile CIs may under-cover). Expressive: 3 decimals.",
         "% FLAME dependencies of the near-neutral set: crop landmarks from the FLAME registration of the same frame; "
         "near-neutral frame chosen by expr_mm computed on the registrations; the criterion uses identity labels only.",
         "% FORMA-Full in-domain (FaMoS TRAIN subjects in training); FORMA-Open and FORMA-DGCNN-Open have FLAME 2023 "
         "among the generators; the fit region was voted on the gallery scans of the same subjects.",
         "% $^\\dagger$ fits: vB fits (free expression), size + shape read canonically (ma_fits.canonical: canonical FR "
         "region, k recalibrated on the canonical d_P), user decision of 28/10/2026 as in ma_tabmain.py."]
    note = {"icp_comp": "  % shape = Rigid ICP shape (D_cs) by definition",
            "ref": "  % distance between registrations of the single captures, expression included; the paper's FR/SR "
                   "references use one neutral per identity and meet the criterion by construction (AUC 1, tautological)"}
    for r, lab in TEX.items():
        T.append(f"{lab} & " + " & ".join(tex(st, r, l) for st in ("P", "E") for l in READ) + " \\\\" + note.get(r, ""))
    (THIS / "rows.tex").write_text("\n".join(T) + "\n")
    check_tables(res)


def check_tables(res: dict) -> None:
    """Assert: the cells read back from table.md and rows.tex are the values of results.json rounded to DEC decimals."""
    import re
    md = [x for x in (THIS / "table.md").read_text().splitlines() if x.startswith("| ") and not x.startswith("| method")]
    tx = [x for x in (THIS / "rows.tex").read_text().splitlines() if not x.startswith("%")]
    assert len(md) == len(tx) == len(ROWS) == len(TEX), (len(md), len(tx))
    for r, a, b in zip(ROWS, md, tx):
        want = [(st, v) for st in ("P", "E") for l in READ for v in (res[st][r][l]["valore"], *res[st][r][l]["ic"])]
        for got in (re.findall(r"\d\.\d+", a.split(" | ", 1)[1]), re.findall(r"\{(\d\.\d+)\}", b.split(" % ")[0])):
            assert len(got) == 12, (r, got)
            for g, (st, v) in zip(got, want):
                assert len(g.split(".")[1]) == DEC[st] and abs(float(g) - v) <= 0.5 * 10 ** -DEC[st] + 1e-12, (r, g, v)
    print(f"[ie] report: {len(ROWS)} rows x 12 numbers in table.md and rows.tex = results.json (assert ok)", flush=True)


def step_report(_a) -> None:
    """table.md and rows.tex from results.json, without recomputing distances or AUCs."""
    j = json.loads((THIS / "results.json").read_text())
    write_tables(j["risultati"], j["insiemi"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("fits", "icp", "eval", "report"))
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    {"fits": step_fits, "icp": step_icp, "eval": step_eval, "report": step_report}[a.step](a)


if __name__ == "__main__":
    main()

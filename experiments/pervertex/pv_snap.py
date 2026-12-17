#!/usr/bin/env python3
"""Per-vertex maps from the FORMA codes (POST HOC, EXPLORATORY): decode + snap onto the surface of the input mesh.

    v3_work/unified_gt/run.sh experiments/pervertex/pv_snap.py --workers 32     (pv.sbatch, snap step; READS THE GT, Ava-256 too)
    v3_work/unified_gt/run.sh experiments/pervertex/pv_snap.py --report         (only results.md and figures from files already written)

Plan: ``design notes (not included)``, "Amendment 28/10" (a). LINEAR decoders of ``pv_train.py`` already
selected, embeddings already computed; no training, no selection. Evaluation = ``pv_eval.evaluate_domain``
(same keys, same pairs, same metrics) with three added methods per encoder:
  * ``linear_rigid``: â realigned as FR (``cgt.Canon.rigid_robust`` towards mu, centring): control;
  * ``linear_snap``: â + barycentre of mu in the canonical frame of the mesh (``pv_eval._mesh_mm``), rigid point-to-point
    ICP on the vertices (``bp.rigid_icp``, thresholds ``ICP_MM``), each point onto the closest point of the surface
    (``ugt.Surface.closest``), then the realignment as FR;
  * ``linear_snap_smooth``: as above with ``N_SMOOTH`` iterations Y <- snap(Y + t(LAM L(Y - X))) (L = uniform Laplacian
    of the template, t = projection onto the tangent plane of the mesh triangle) before the realignment.
ẑ = â^c / weighted centroid size (size from the mesh). No true correspondence in the methods: the true points enter only
the controls (RMS excess of the placement) and the saliency map (``fig_pairs.npz``).

Outputs in ``experiments/runs/evidence/posthoc/pervertex/snap/``: ``mesh.csv``, ``pairs.csv``, ``criteria.json``,
``controls.json``, ``paired.csv`` (paired CIs), ``results.md`` (generated Reading), ``heatmaps.png``, ``pair_<domain>.png``,
``fig_pairs.json``; in ``experiments/runs/pervertex/snap/``: ``fig_data.npz``, ``fig_pairs.npz`` (for ``pv_saliency.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

import pv_eval as pe  # noqa: E402  (paths, truth, embeddings, evaluation)

pt = pe.pt
OUT, RUNS = pe.OUT / "snap", pe.RUNS / "snap"
ICP_MM = (1000.0, 10.0)
LAM, N_SMOOTH = 0.5, 3
METHODS = ("linear_rigid", "linear_snap", "linear_snap_smooth")
PRIMARY = ("linear_snap", "linear_snap_smooth")
FIG_DOMS = ("hifi3d", "facescape", "faceverse_neutral")
N_COST = 20
TABLES = {"hifi3d": pe.EV / "trainer_v3/factorized/scale_tables/hifi3d_eval.npz",
          "facescape": pe.EV / "trainer_v3/factorized/scale_tables/devfs_eval.npz",
          "faceverse_neutral": pe.EV / "faceverse_neutral/scale_tables/fv_eval.npz"}


# --------------------------------------------------------------------------------------------- snap

_G: dict = {}


def template() -> tuple[np.ndarray, object]:
    """(weighted barycentre of mu, matrix of the neighbour mean on the triangle graph of the template)."""
    if not _G:
        import scipy.sparse as sp
        W = pt.weights()
        F, n = pt._W["F"], len(W)
        i, j = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]
        A = sp.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        A.data[:] = 1.0                                   # each edge once
        _G.update(ctr=W @ pt._W["mu"], avg=sp.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A)
    return _G["ctr"], _G["avg"]


def place_snap(V: np.ndarray, F: np.ndarray, Ah: np.ndarray) -> dict:
    """X (after the ICP), Y (snap), Ys (snap + smooth), median distance of X from the surface, cumulative seconds."""
    import bp
    from ugt import Surface
    ctr, avg = template()
    t0 = time.perf_counter()
    X0 = Ah + ctr
    T = np.eye(4)
    for thr in ICP_MM:
        T = bp.rigid_icp(X0, V, thr, T)
    X = X0 @ T[:3, :3].T + T[:3, 3]
    t_icp = time.perf_counter() - t0
    surf = Surface(V, F)
    c = surf.closest(X)
    Y = c["point"]
    t_snap = time.perf_counter() - t0
    Ys, tri = Y, c["tri"]
    for _ in range(N_SMOOTH):
        D = Ys - X
        d = LAM * (avg @ D - D)
        Tr = V[F[tri]]
        n = np.cross(Tr[:, 1] - Tr[:, 0], Tr[:, 2] - Tr[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        c2 = surf.closest(Ys + d - (d * n).sum(1, keepdims=True) * n)
        Ys, tri = c2["point"], c2["tri"]
    return {"X": X, "Y": Y, "Ys": Ys, "d_icp": float(np.median(c["dist"])),
            "t_icp": t_icp, "t_snap": t_snap, "t_smooth": time.perf_counter() - t0}


def _task(task) -> dict:
    dom, key, A = task
    V, F = pe._mesh_mm(dom, key)
    return {m: place_snap(V, F, Ah) for m, Ah in A.items()}


def realign(cn, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(â^c, ẑ): robust rigid towards mu (as FR), centring with the weighted barycentre, size of the configuration."""
    a = cn.rigid_robust(Y)["a"]
    ac = a - cn.centroid(a)[:, None]
    return ac, pt.norm_cfg(ac)


def snap_methods(dom, keys, T, P, emb, decs, cn, workers, ctrl, fig) -> dict:
    """Hook of ``pv_eval.evaluate_domain``: {model: {method: (â, ẑ)}} on the keys of the domain."""
    import multiprocessing as mp
    from cgt import rigid_fit
    t0 = time.time()
    W = pt.weights()
    ctr, _ = template()
    A = {m: pt.decode(decs[m]["linear"], np.stack([emb[m][0][k] for k in keys])) for m in emb}
    tasks = [(dom, k, {m: A[m][i] for m in A}) for i, k in enumerate(keys)]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_task, tasks, chunksize=4)
    out = {}
    for m in A:
        X, Y, Ys = (np.stack([r[m][k] for r in res]) for k in ("X", "Y", "Ys"))
        out[m] = {"linear_rigid": realign(cn, A[m] + ctr), "linear_snap": realign(cn, Y),
                  "linear_snap_smooth": realign(cn, Ys)}
        ctrl[f"{dom}_{m}_icp_dist_to_surface_median_mm"] = float(np.median([r[m]["d_icp"] for r in res]))
        if dom != "famos":                                # true points on the mesh: placement excess
            Pk = np.stack([T[k[0]]["P_mm"] for k in keys])
            Xo = np.empty_like(X)
            for i in range(len(keys)):                    # rigid_fit: one target per call
                R, t = rigid_fit(A[m][i:i + 1], Pk[i], W[None])
                Xo[i] = A[m][i] @ R[0].T + t[0]
            rms = lambda Q: np.sqrt(np.einsum("v,nv->n", W, ((Q - Pk) ** 2).sum(-1)))  # noqa: E731
            ctrl[f"{dom}_{m}_placement_excess_rms_median_mm"] = float(np.median(rms(X) - rms(Xo)))
    fig[f"pairkeys|{dom}"] = np.asarray([[*keys[a], *keys[b]] for a, b in P[:, :2]])
    print(f"[pv-snap] {dom}: snap of {len(keys)} meshes in {time.time() - t0:.0f}s", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ cost

def cost(decs: dict, ck: dict) -> dict:
    """Median over ``N_COST`` HIFI3D meshes (the first keys without crop), Compact, process pinned to one core."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    Z, _ = pe.embeddings("compact", "hifi3d")
    keys = [k for k in sorted(Z) if k[1] != "crop"][:N_COST]
    A = pt.decode(decs["compact"]["linear"], np.stack([Z[k] for k in keys]))
    t = {"t_icp": [], "t_snap": [], "t_smooth": []}
    nv = []
    place_snap(*pe._mesh_mm("hifi3d", keys[0]), A[0])     # warm-up: import of open3d and Embree
    for k, Ah in zip(keys, A):
        V, F = pe._mesh_mm("hifi3d", k)
        r = place_snap(V, F, Ah)
        for q in t:
            t[q].append(r[q])
        nv.append(len(V))
    return {**{f"{q}_ms": float(np.median(v) * 1e3) for q, v in t.items()}, "n_mesh": len(keys),
            "n_vertices_median": float(np.median(nv)), "core": "one (sched_setaffinity), loading excluded"}


# ------------------------------------------------------------------------------------------------ figures

def fig_pairs(fig: dict, ck: dict) -> dict:
    """The pairs of the ``pv_eval.figures`` figures (same rule) and what ``pv_saliency.py`` needs."""
    from ugt import Surface
    js, arr = {}, {}
    for d in FIG_DOMS:
        r = fig[f"pair_r|{d}|compact|linear"]
        ok = np.isfinite(r) & np.isfinite(fig[f"pairmap|{d}|-|fit_gnm"]).all(1) & \
            np.isfinite(fig[f"pairmap|{d}|-|fit_flame2023"]).all(1)
        k = int(np.flatnonzero(ok)[np.argmin(np.abs(r[ok] - np.median(r[ok])))])
        sa, ta, sb, tb = (str(x) for x in fig[f"pairkeys|{d}"][k])
        T = pe.truth(d, pe_cn(), {})                     # only the true points for the saliency map
        for tag, key in (("a", (sa, ta)), ("b", (sb, tb))):
            V, F = pe._mesh_mm(d, key)
            c = Surface(V, F).closest(T[key[0]]["P_mm"])
            arr[f"{d}|{tag}|vidx"], arr[f"{d}|{tag}|bary"] = F[c["tri"]], c["bary"]
            arr[f"{d}|{tag}|n_vertices"] = len(V)
            arr[f"{d}|{tag}|dist_mm"] = c["dist"]
        arr[f"{d}|true"] = fig[f"pairmap_true|{d}"][k]
        ops = {}
        for m in ("compact", "open"):
            hit = sorted(pe.EMB_ROOT[d].glob(f"data_*/{pe.EMB_TAG[m][0]}*/zs_zeroshot/embeddings.npz"))[0]
            key_txt = dict(x.split("=", 1) for x in (hit.parents[1] / "eval_key.txt").read_text().split())
            c, dpu = pe.form_params(m, ck[m])
            ops[m] = {"ops": key_txt["data_dir"], "embeddings": str(hit), "c": c, "dp_per_unit": dpu,
                      "checkpoint": str(ck[m])}
        js[d] = {"pair": k, "a": [sa, ta], "b": [sb, tb], "r_compact_linear": float(r[k]),
                 "median_r_domain": float(np.median(r[ok])), "models": ops, "scale_table": str(TABLES[d])}
    (OUT / "fig_pairs.json").write_text(json.dumps(js, indent=1) + "\n")
    np.savez(RUNS / "fig_pairs.npz", **arr)
    return js


_CN: list = []


def pe_cn():
    if not _CN:
        import cgt
        _CN.append(cgt.Canon())
    return _CN[0]


def figures(fig: dict, js: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    pt.weights()
    tri = Triangulation(pt._W["mu"][:, 0], pt._W["mu"][:, 1], pt._W["F"])
    cols = [("compact", "linear", "Compact lin."), ("compact", "linear_snap", "Compact snap"),
            ("open", "linear", "Open lin."), ("open", "linear_snap", "Open snap"),
            ("-", "fit_gnm", "fit GNM"), ("-", "fit_flame2023", "fit FLAME 2023")]
    doms = [d for d in pe.CLEAN + ("faceverse",) if f"heat|{d}|compact|linear_snap" in fig]
    vals = [fig.get(f"heat|{d}|{m}|{meth}") for d in doms for m, meth, _ in cols]
    vmax = float(np.nanpercentile(np.concatenate([v for v in vals if v is not None]), 99))
    f, ax = plt.subplots(len(doms), len(cols), figsize=(2.4 * len(cols), 2.8 * len(doms)), squeeze=False)
    for i, d in enumerate(doms):
        for j, (m, meth, lab) in enumerate(cols):
            a = ax[i, j]
            v = fig.get(f"heat|{d}|{m}|{meth}")
            if v is not None:
                h = a.tripcolor(tri, v, shading="gouraud", cmap="magma", vmin=0.0, vmax=vmax)
            a.set_aspect("equal")
            a.axis("off")
            a.set_title(f"{pe.NAME[d]}: {lab}" if i == 0 or j == 0 else lab, fontsize=7)
    f.colorbar(h, ax=ax, shrink=0.6, label="per-vertex error, median across identities (mm)")
    f.savefig(OUT / "heatmaps.png", dpi=130, bbox_inches="tight")
    plt.close(f)
    out = ["heatmaps.png"]
    for d, v in js.items():
        k = v["pair"]
        panels = [("true", fig[f"pairmap_true|{d}"][k])] + [(lab, fig[f"pairmap|{d}|{m}|{meth}"][k]) for m, meth, lab in cols]
        name = f"pair_{d}.png"
        pe.plot_maps(OUT / name, panels, f"{pe.NAME[d]}: pair {k} (r Compact lin. = {v['r_compact_linear']:.2f}, median "
                     f"of the domain {v['median_r_domain']:.2f}); |a_i - a_j| per vertex, mm",
                     float(max(np.percentile(x, 99) for _, x in panels)))
        out.append(name)
    return out


# ------------------------------------------------------------------------------------------------ report

def report() -> None:
    mesh, pairs = pd.read_csv(OUT / "mesh.csv"), pd.read_csv(OUT / "pairs.csv")
    crit, ctrl = json.loads((OUT / "criteria.json").read_text()), json.loads((OUT / "controls.json").read_text())
    fmt, NAME = pe.fmt, pe.NAME
    keep_m = ("linear", "linear_rigid", "linear_snap", "linear_snap_smooth", "size_only", "fit_gnm", "fit_flame2023", "icp")
    L = ["# Per-vertex maps from the FORMA codes: decode + snap",
         "",
         "**POST HOC, EXPLORATORY.** Plan `design notes (not included)`, \"Amendment 28/10\" (commit <commit>, before "
         "any number). Generated by `experiments/pervertex/pv_snap.py` (definitions in the docstring) with `pv_eval.evaluate_domain`: "
         "same meshes, pairs and metrics as `../results.md`. Linear decoders already selected, no training. Ava-256 ONLY "
         f"descriptive. 95% percentile CI, {pe.N_BOOT} replicates per subject. MLP omitted (unchanged, in `../results.md`); "
         "`icp` row copied from `../pairs.csv` (same pairs, not recomputed).", "",
         "## Verdict (C1 and C2 of sec. 4, method in place of the linear decoder)", ""]
    for meth, cm in crit.items():
        for m, c in cm.items():
            L.append(f"- **{m}, {meth}**: {c['verdict']} ({c['n_pass']}/4 clean domains with C1 and C2).")
            for d, v in c["domains"].items():
                L.append(f"  - {NAME[d]}: r {v['r_linear']:.3f} (size only {v['r_size_only']:.3f}) -> C1 "
                         f"{'yes' if v['C1'] else 'no'}; shape {v['shape_linear_mm']:.2f} mm vs "
                         f"{v['shape_size_only_mm']:.2f} (x{v['shape_ratio']:.2f}) -> C2 {'yes' if v['C2'] else 'no'}")
    L += ["", "## 1. Per mesh (5 variants without crop; mm, median [CI])", "",
          "| domain | model | method | n | weighted RMS | median per-vertex error | shape-only error | common share RMS | "
          "common share shape |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in mesh[(mesh["insieme"] == "nocrop") & mesh["metodo"].isin(keep_m)].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_mesh']} | {fmt(r, 'rms')} | "
                 f"{fmt(r, 'vmed')} | {fmt(r, 'shape')} | {r['bias_share_rms']:.2f} | {r['bias_share_shape']:.2f} |")
    L += ["", "## 2. Per pair (different identities, different variants without crop)", "",
          "MdAE = per-vertex median of |m̂ - m| (mm); r = Pearson across the vertices; medians over the pairs.", "",
          "| domain | model | method | pairs | MdAE mm | r |", "|---|---|---|---|---|---|"]
    for _, r in pairs[pairs["metodo"].isin(keep_m)].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_coppie']} | {fmt(r, 'mdae')} | "
                 f"{fmt(r, 'r', 3)} |")
    dm = ("linear", "linear_rigid", "linear_snap", "linear_snap_smooth")
    L += ["", "### RMS of the difference vs d_F and FR (point, same pairs)", "",
          "| domain | model | method | Spearman(RMS, FR) | Spearman(d_F, FR) | MdAE RMS-FR mm | MdAE d_F-FR mm |",
          "|---|---|---|---|---|---|---|"]
    for _, r in pairs[pairs["metodo"].isin(dm)].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['sp_rms_FR']:.3f} | {r['sp_dF_FR']:.3f} | "
                 f"{r['mdae_rms_FR_mm']:.2f} | {r['mdae_dF_FR_mm']:.2f} |")
    L += ["", "## 3. Discretization (mm)", "",
          "`pair` = median_k |m̂(a, b) - m̂(a, b')|; `mesh` = median_k ||â(s, t) - â(s, t')|| across variants.", "",
          "| domain | model | method | pair | mesh |", "|---|---|---|---|---|"]
    for _, r in pairs[pairs["metodo"].isin(dm) & pairs["disc_pair_mm"].notna()].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['disc_pair_mm']:.3f} | {r['disc_mesh_mm']:.3f} |")
    L += ["", "## 4. Crop (per mesh, descriptive)", "",
          "| domain | model | method | n | RMS | shape-only error |", "|---|---|---|---|---|---|"]
    for _, r in mesh[(mesh["insieme"] == "crop") & mesh["metodo"].isin(dm + ("size_only",))].iterrows():
        L.append(f"| {NAME[r['dominio']]} | {r['modello']} | {r['metodo']} | {r['n_mesh']} | {fmt(r, 'rms')} | {fmt(r, 'shape')} |")
    L += ["", "## 5. Cost and controls", "", "```", json.dumps(ctrl, indent=1), "```", "",
          "Figures: `heatmaps.png` (per-vertex error, median across identities), `pair_<domain>.png` (the pairs of "
          "`../pair_<domain>.png`, with the snap), `saliency.png` (`pv_saliency.py`).", ""]
    P = paired()
    P.to_csv(OUT / "paired.csv", index=False)
    L += ["## 6. Paired comparisons per subject (method - reference, same pairs)", "",
          f"Difference of the medians over the pairs, 95% percentile CI with the same {pe.N_BOOT} per-subject replicates of "
          "`pv_eval.counts` (seed 1234, pairs weighted c_a c_b), on the pairs where both methods are finite. r: "
          "positive = method better; MdAE: negative = method better. Numbers in `paired.csv`.", "",
          "| domain | model | method | reference | pairs | Δ median r | Δ median MdAE mm |", "|---|---|---|---|---|---|---|"]
    for (d, m, meth, ref), g in P.groupby(["dominio", "modello", "metodo", "riferimento"], sort=False):
        r, e = g.set_index("metrica").loc["r"], g.set_index("metrica").loc["mdae"]
        L.append(f"| {NAME[d]} | {m} | {meth} | {ref} | {r['n_coppie']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] |")
    sal = json.loads((OUT / "saliency.json").read_text()) if (OUT / "saliency.json").exists() else {}
    (OUT / "results.md").write_text("\n".join(L + [""] + reading(mesh, pairs, P, crit, ctrl, sal)) + "\n")


REFS = ("linear", "fit_gnm", "fit_flame2023")


def paired() -> pd.DataFrame:
    """Δ = median(method) - median(reference) of r and per-pair MdAE, per replicate (``pe.counts``, pairs weighted c_a c_b),
    on the pairs where both are finite; MdAE rebuilt from the maps as in ``pv_eval.add_pairs``. Control: the
    medians and the unpaired CIs of r reproduce ``pairs.csv`` (same replicates)."""
    pairs = pd.read_csv(OUT / "pairs.csv").set_index(["dominio", "modello", "metodo"])
    rows = []
    with np.load(RUNS / "fig_data.npz") as z:
        for d in [d for d in pe.DOMAINS if f"pairs|{d}" in z.files]:
            p = z[f"pairs|{d}"]
            n = int(p.max()) + 1
            if len(np.unique(p)) != n:
                raise SystemExit(f"{d}: subjects without pairs, replicates differ from pv_eval")
            C = pe.counts(n)
            Wp = C[:, p[:, 0]] * C[:, p[:, 1]]
            mt = z[f"pairmap_true|{d}"]

            def get(m, meth):
                mh = z[f"pairmap|{d}|{m}|{meth}"]
                ok = np.isfinite(mh).all(1)
                v = {"r": z[f"pair_r|{d}|{m}|{meth}"], "mdae": np.where(ok, np.median(np.abs(mh - mt), 1), np.nan)}
                for k in v:                               # control against pairs.csv
                    ref = pairs.loc[(d, m, meth)]
                    got = pe.med_ci(v[k], Wp)
                    if max(abs(got[0] - ref[k]), abs(got[1] - ref[f"{k}_lo"]), abs(got[2] - ref[f"{k}_hi"])) > 1e-9:
                        raise SystemExit(f"{d} {m} {meth} {k}: {got} vs pairs.csv")
                return v

            for m in ("compact", "open"):
                for meth in PRIMARY:
                    A = get(m, meth)
                    for ref in REFS:
                        B = get(m if ref == "linear" else "-", ref)
                        for k in ("r", "mdae"):
                            ok = np.isfinite(A[k]) & np.isfinite(B[k])
                            dr = pe.wmed_rep(A[k][ok], Wp[:, ok]) - pe.wmed_rep(B[k][ok], Wp[:, ok])
                            rows.append({"dominio": d, "modello": m, "metodo": meth, "riferimento": ref, "metrica": k,
                                         "n_coppie": int(ok.sum()), "diff": float(dr[0]),
                                         "lo": float(np.percentile(dr[1:], 2.5)), "hi": float(np.percentile(dr[1:], 97.5))})
    return pd.DataFrame(rows)


def _fmt_comma(x: float, nd: int = 3, sign: bool = True) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def reading(mesh, pairs, P, crit, ctrl, sal) -> list:
    """The "Reading" section, generated from the csv and json files (no number written by hand)."""
    NAME = pe.NAME
    LAB = {"linear_snap": "snap", "linear_snap_smooth": "snap+smooth"}

    def cell(r):
        return f"{NAME[r['dominio']]} {r['modello'].capitalize()} {_fmt_comma(r['diff'])} [{_fmt_comma(r['lo'])}, {_fmt_comma(r['hi'])}]"

    def groups(q, metric):
        """(better, CI with 0, worse) of the method, as lists of cells."""
        good = (q["lo"] > 0) if metric == "r" else (q["hi"] < 0)
        bad = (q["hi"] < 0) if metric == "r" else (q["lo"] > 0)
        return ["; ".join(cell(r) for _, r in q[x].iterrows()) or "none" for x in (good, ~good & ~bad, bad)]

    clean = list(pe.CLEAN)
    L = ["## Reading", "",
         "Generated by `pv_snap.reading` from the files of this folder. Ava-256 is DESCRIPTIVE in every comparison "
         "(label \"(descr.)\"); FaceVerse with expressions is a failure case.", ""]
    for meth, cm in crit.items():
        L.append(f"- **Preregistered verdict, {LAB[meth]}:** " + "; ".join(
            f"{m} {c['verdict']} ({c['n_pass']}/4 clean domains with C1 and C2; C1 on "
            f"{', '.join(NAME[d] for d, v in c['domains'].items() if v['C1']) or 'none'}; C2 on "
            f"{', '.join(NAME[d] for d, v in c['domains'].items() if v['C2']) or 'none'}; shape x"
            f"{_fmt_comma(min(v['shape_ratio'] for v in c['domains'].values()), 2, False)}-"
            f"{_fmt_comma(max(v['shape_ratio'] for v in c['domains'].values()), 2, False)} relative to size only)"
            for m, c in cm.items()) + ".")
    q = mesh[(mesh["insieme"] == "nocrop") & mesh["dominio"].isin(clean)].set_index(["dominio", "modello", "metodo"])["shape"]
    ds = [q[(d, m, meth)] - q[(d, m, "linear")] for d in clean for m in ("compact", "open") for meth in PRIMARY]
    L.append(f"- **Shape per mesh:** snap and snap+smooth change the shape-only error by {_fmt_comma(min(ds), 2)} to {_fmt_comma(max(ds), 2)} "
             "mm relative to the linear one on the clean domains (point estimates).")
    for meth in PRIMARY:
        for ref, txt in (("linear", "vs the linear"), ("fit_gnm", "vs the GNM fit"), ("fit_flame2023", "vs the FLAME 2023 fit")):
            for k, kt in (("r", "median r"), ("mdae", "per-vertex MdAE")):
                g = groups(P[(P["metodo"] == meth) & (P["riferimento"] == ref) & (P["metrica"] == k)], k)
                L.append(f"- **{LAB[meth]} {txt}, {kt} (paired Δ [95% CI]):** better (CI excluding 0): {g[0]}. "
                         f"Not distinguishable (CI with 0): {g[1]}. Worse: {g[2]}.")
    pb = mesh[(mesh["insieme"] == "nocrop") & (mesh["metodo"] == "linear_snap") & mesh["dominio"].isin(("hifi3d", "facescape", "famos"))]
    dist = [v for k, v in ctrl.items() if k.endswith("_icp_dist_to_surface_median_mm")]
    exc = [v for k, v in ctrl.items() if k.endswith("_placement_excess_rms_median_mm")]
    L.append(f"- **Why C2 does not move (UNMEASURED HYPOTHESIS):** the snap removes only the error component normal "
             "to the surface; if the per-mesh error is mostly tangential and common to the domain, the snap cannot "
             "reduce it. The normal/tangential decomposition was not measured. Measured: the points after the ICP lie "
             f"{_fmt_comma(min(dist), 2, False)}-{_fmt_comma(max(dist), 2, False)} mm from the surface (medians per domain); common share "
             f"of the error with the snap {_fmt_comma(pb['bias_share_rms'].min(), 2, False)}-{_fmt_comma(pb['bias_share_rms'].max(), 2, False)} "
             "(RMS) on HIFI3D, FaceScape and FaMoS; the placement without truth adds "
             f"{_fmt_comma(min(exc), 2, False)}-{_fmt_comma(max(exc), 2, False)} mm of RMS relative to the optimal rigid one.")
    dp = pairs[pairs["disc_pair_mm"].notna()].set_index(["dominio", "modello", "metodo"])["disc_pair_mm"]
    dd = [dp[(d, m, meth)] - dp[(d, m, "linear")] for d, m, meth in dp.index if meth in PRIMARY]
    L.append(f"- **Discretization:** the per-pair map changes across variants by {_fmt_comma(min(dd))} to {_fmt_comma(max(dd))} mm relative "
             "to the linear one (snap and snap+smooth, all domains with variants; point estimates).")
    c = ctrl.get("snap_cost", {})
    if c:
        L.append(f"- **Cost per mesh** (one core, loading excluded, median over {c['n_mesh']} HIFI3D meshes of "
                 f"{c['n_vertices_median']:.0f} vertices): ICP {c['t_icp_ms']:.0f} ms, snap +{c['t_snap_ms'] - c['t_icp_ms']:.0f} ms, "
                 f"smooth +{c['t_smooth_ms'] - c['t_snap_ms']:.0f} ms.")
    if sal:
        dz = {m: [v for k, v in s.items() if k.endswith("maxabs_dZ_vs_saved")] for m, s in sal.items()}
        L.append("- **Saliency (`saliency.png`, qualitative, no metric):** the gradient of d_F is concentrated in "
                 "isolated spots, with no visible relation to the regions where |a_i - a_j| is large (reading by eye "
                 "of the figure). Control: [s, u] of the forward vs the saved embeddings, max |Δ| " + "; ".join(
                     f"{m} {max(v):.1e}" for m, v in dz.items()) + " (TF32 off here).")
    return L


def same_as_pv_eval(mesh: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Maximum deviation of the recomputed rows (linear, MLP, size only, fit) from those of ``pv_eval``."""
    out = {}
    for name, new, cols, by in (("mesh", mesh, ["rms", "vmed", "shape"], ["dominio", "modello", "metodo", "insieme"]),
                                ("pairs", pairs, ["mdae", "r"], ["dominio", "modello", "metodo"])):
        old = pd.read_csv(pe.OUT / f"{name}.csv")
        j = new.merge(old, on=by, suffixes=("", "_old"))
        out[f"{name}_rows_compared"] = len(j)
        out[f"{name}_max_abs_diff"] = float(max(np.nanmax(np.abs(j[c] - j[f"{c}_old"])) for c in cols))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--domains", default=",".join(pe.DOMAINS))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.report:
        report()
        return
    cn = pe_cn()
    models = ["compact", "open"]
    decs = {m: pt.load_decoders(m) for m in models}
    ck = pe.checkpoints()
    ctrl, fig, M, Pr = {"checkpoints": {m: str(v) for m, v in ck.items()}}, {}, [], []

    def extra(dom, keys, T, P, emb):
        return snap_methods(dom, keys, T, P, emb, decs, cn, a.workers, ctrl, fig)

    for d in a.domains.split(","):
        mr, pr = pe.evaluate_domain(d, models, decs, ck, cn, a.workers, ctrl, fig, extra=extra, icp=False)
        M += mr
        Pr += pr
    mesh, pairs = pd.DataFrame(M), pd.DataFrame(Pr)
    ctrl["same_as_pv_eval"] = same_as_pv_eval(mesh, pairs)
    old = pd.read_csv(pe.OUT / "pairs.csv")
    pairs = pd.concat([pairs, old[(old["metodo"] == "icp") & old["dominio"].isin(pairs["dominio"])]], ignore_index=True)
    mesh.to_csv(OUT / "mesh.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    (OUT / "criteria.json").write_text(json.dumps({m: pe.criteria(pairs, mesh, m) for m in PRIMARY}, indent=1) + "\n")
    np.savez_compressed(RUNS / "fig_data.npz", **{k: np.asarray(v) for k, v in fig.items()})
    js = fig_pairs(fig, ck) if all(f"pairkeys|{d}" in fig for d in FIG_DOMS) else {}
    ctrl["figures"] = figures(fig, js)
    ctrl["snap_cost"] = cost(decs, ck)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    report()


if __name__ == "__main__":
    main()

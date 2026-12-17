#!/usr/bin/env python3
"""Encoder recall and "retrieve, then verify" on a large gallery: Ava-256, 200 subjects x 5 non-crop variants =
1,000 meshes, query = every mesh, gallery = the other 999, positives = the other 4 variants. Rules in
``design notes (not included)`` (committed before the numbers). DESCRIPTIVE.

    v3_work/unified_gt/run.sh experiments/retrieve_verify/rv_ava.py          (rv_ava.sbatch: CPU node)

No new registration: ICP + Chamfer in mm for all 499,500 pairs already on disk (read only), matrix with
``zs_expr_summarize.facebench_distances`` (blmm of the test: different subjects at different topologies and same subject) and
``icp_same_mm.npz`` (different subjects, same topology), row = query (the convention of those functions). d_F with
``fact_paired.distances`` on the embeddings already computed (``conf_eval.embeddings``). Encoder order, hybrid and
retrieval: ``rv.enc_order``, ``rv.hybrid``, ``ei.retrieval``; replicates ``famos_eval.bootstrap_counts(200, 1000,
boot_seed)`` = those of ``conf_eval``. No writes under ``experiments/runs/ava256_conf``.

Outputs in ``experiments/runs/evidence/retrieve_verify/ava_gallery/``: ``metrics.csv`` (column ``fonte``), ``checks.json``,
``results.md`` (every number with ``metrics.csv:row``).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (THIS, REPO / "experiments/full_matrix", REPO / "experiments/ava256"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rv  # noqa: E402  (read only: enc_order, hybrid, ei)
import conf_common as acc  # noqa: E402
import conf_eval as ce  # noqa: E402  (read only: embeddings)

ei = rv.ei
SPEC = REPO / "experiments/runs/evidence/massive_eval/ava256/spec.json"
EVID = REPO / "experiments/runs/evidence/retrieve_verify/ava_gallery"
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")
# (key, encoder of the spec, fact_paired reading, label): readings fixed in design notes (not included)
ENC = [("s1234|form_cal", "factorized_s1234", "form_cal", "compact s1234, d_F cal."),
       ("s1234|form", "factorized_s1234", "form", "compact s1234, d_F c=1"),
       ("open|form_cal", "massive_open", "form_cal", "open, d_F cal."),
       ("main|form_cal", "massive_main", "form_cal", "full, d_F cal.")]
MAIN = ("open|form_cal", "s1234|form_cal")         # primary cell, k = 10 (design notes (not included))
KS = (1, 5, 10, 20, 50)
ICP = "icp|mm"


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def load(s: dict) -> tuple[dict, np.ndarray, dict, dict]:
    """{key: 1000 x 1000 matrix} (encoders symmetric, ICP row = query), subject per mesh, sources, checks."""
    import fm_eval as fm
    fp, be, blmm = fm.fp, fm.be, fm.blmm
    subjects = sorted(s["subjects"])
    idx = be.zes.Index(subjects)                                     # 6 topologies, crop included
    pos = np.asarray([idx.pos[(x, t)] for x in subjects for t in NOCROP])
    subj = np.repeat(np.arange(len(subjects)), len(NOCROP))
    n = len(pos)
    iu, ju = np.triu_indices(n, 1)
    D, src, ck = {}, {}, {}
    cols = s["columns"]
    for key, model, read, _ in ENC:
        m = cols["models"].get(model) or cols["desc_models"][model]
        Z, ckpt = ce.embeddings(acc.rp(m["embeddings"]), idx)
        if ckpt.resolve() != acc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{model}: embeddings with checkpoint {ckpt}, expected {m['checkpoint']}")
        Z = Z[pos]
        if not np.isfinite(Z).all():
            raise SystemExit(f"{model}: non-finite embeddings")
        d = fp.distances(Z, iu, ju, ckpt, (float(m["c"]), float(m["c"])))[read]
        D[key] = np.zeros((n, n))
        D[key][iu, ju] = D[key][ju, iu] = d
        src[key] = f"{m['embeddings']}; fact_paired.distances {read} c={float(m['c']) if read == 'form_cal' else 1.0:.4f}"
    # ICP: the facebench_distances matrix (blmm of the view), then the same topology from icp_same_mm.npz
    name = blmm.register_spec(s["_path"])
    root = blmm.view_root(name) / "mm"
    M = be.zes.facebench_distances(root, "rigid_icp_chamfer", idx)
    same = acc.rp(s["out"]["work"]) / "desc" / "icp_same_mm.npz"
    with np.load(same) as z:
        if [str(x) for x in z["subjects"]] != subjects:
            raise SystemExit(f"{same}: subjects differ from the spec")
        a, b = np.asarray(z["iu"]), np.asarray(z["ju"])
        tops = [str(t) for t in z["topologies"]]
        V = np.asarray(z["values_rigid_icp_chamfer"], np.float64)
        sec = np.asarray(z["seconds"], np.float64)
    for t in NOCROP:
        r = idx.rows(t)
        M[r[a], r[b]] = M[r[b], r[a]] = V[tops.index(t)]
    Di = M[np.ix_(pos, pos)]
    off = ~np.eye(n, dtype=bool)
    ck["icp_non_finite_fuori_diagonale"] = int((~np.isfinite(Di[off])).sum())
    if ck["icp_non_finite_fuori_diagonale"]:
        raise SystemExit(f"ICP: {ck['icp_non_finite_fuori_diagonale']} non-finite distances")
    np.fill_diagonal(Di, 0.0)
    D[ICP] = Di
    src[ICP] = (f"{rel(root)}/matrices + matrices_same/rigid_icp_chamfer (zs_expr_summarize.facebench_distances) + "
                f"{rel(same)} (same topology); row = query")
    # check: = column mm_rigid_icp_chamfer of the test's loader (different topologies) and = icp_same (same)
    G = fm.geo_columns(name, idx)["mm_rigid_icp_chamfer"][np.ix_(pos, pos)]
    tp = np.asarray(NOCROP)[np.tile(np.arange(len(NOCROP)), len(subjects))]
    cross = off & (tp[:, None] != tp[None, :])
    ck["icp_vs_geo_columns_topologies_different"] = {"coppie_ordered": int(cross.sum()),
                                                  "max_abs": float(np.abs(Di[cross] - G[cross]).max())}
    st = (tp[:, None] == tp[None, :]) & (subj[:, None] != subj[None, :])
    ref = np.concatenate([V[tops.index(t)] for t in NOCROP])
    ck["icp_same_topology"] = {"coppie_ordered": int(st.sum()), "attese": 2 * len(ref),
                                  "multiinsieme_uguale_a_icp_same": bool(np.array_equal(np.sort(Di[st])[::2], np.sort(ref)))}
    ck["icp_s_per_coppia"] = {"media": float(sec.mean()), "n": int(sec.size), "fonte": f"{rel(same)} seconds"}
    return D, subj, src, ck


def brute(De: np.ndarray, Dv: np.ndarray, subj: np.ndarray, k: int) -> tuple[float, float]:
    """Independent check (design notes (not included)): recall@k and rank-1 of the hybrid, plain mean over the queries."""
    rec, r1 = [], []
    for q in range(len(De)):
        g = np.delete(np.arange(len(De)), q)
        top = g[np.argsort(De[q, g], kind="stable")[:k]]       # at equal distance, lower index first
        pos = subj[top] == subj[q]
        rec.append(pos.any())
        v = Dv[q, top]
        r1.append(pos[v == v.min()].mean())
    return float(np.mean(rec)), float(np.mean(r1))


def main() -> None:
    import famos_eval as fe
    t0 = time.time()
    s = acc.load(SPEC)
    D, subj, dsrc, ck = load(s)
    n, ns = len(subj), len(set(subj))
    seed = int(s["boot_seed"])
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, seed)])
    wq = counts[:, subj].astype(np.float64)
    ck.update(n_mesh=n, n_soggetti=ns, positivi_per_query=sorted({int((subj == x).sum() - 1) for x in subj}))

    def W(x):
        return (wq @ x) / wq.sum(1)

    P_ALL, k_all = n * (n - 1) // 2, n - 1
    s_pair = ck["icp_s_per_coppia"]["media"]
    R, src = {}, {}
    per_q = {}
    for key in [ICP] + [k for k, *_ in ENC]:
        r1, ap = ei.retrieval(D[key], subj)
        per_q[key] = r1
        for met, x in (("rank1", r1), ("mAP", ap)):
            R[("solo", key, "-", "-", met)] = W(x)
            src[("solo", key, "-", "-", met)] = f"{dsrc[key]}; ei.retrieval"
    R[("cost", ICP, "-", k_all, "coppie")] = np.full(1, float(P_ALL))
    src[("cost", ICP, "-", k_all, "coppie")] = "all unordered pairs"
    R[("cost", ICP, "-", k_all, "ore_core")] = np.full(1, P_ALL * s_pair / 3600)
    src[("cost", ICP, "-", k_all, "ore_core")] = f"pairs x mean s per pair ({ck['icp_s_per_coppia']['fonte']})"
    for ke, *_ in ENC:
        order = rv.enc_order(D[ke])
        gen = subj[order] == subj[:, None]
        De = D[ke]
        ck[f"pari_al_minimo|{ke}"] = int(sum((De[q, order[q]] == De[q, order[q, 0]]).sum() > 1 for q in range(n)))
        for k in KS + (k_all,):
            rec = W(gen[:, :k].any(1).astype(np.float64))
            r1, _ = ei.retrieval(rv.hybrid(order, D[ICP], k), subj)
            if k == k_all:
                ck[f"k{k_all}_uguale_a_icp|{ke}"] = float(np.abs(r1 - per_q[ICP]).max())
                continue
            if k == 1:
                ck[f"k1_uguale_all_encoder|{ke}"] = float(np.abs(r1 - per_q[ke]).max())
            if ke in MAIN:
                b = brute(De, D[ICP], subj, k)
                ck[f"forza_bruta|{ke}|k{k}"] = float(max(abs(b[0] - rec[0]), abs(b[1] - r1.mean())))
            R[("recall", ke, "-", k, "recall@k")] = rec
            src[("recall", ke, "-", k, "recall@k")] = f"{dsrc[ke]}; order of ei.retrieval"
            key = ("ibrido", ke, ICP, k, "rank1")
            R[key] = W(r1)
            src[key] = f"top-k: {dsrc[ke]}; re-ranking: {dsrc[ICP]}; ei.retrieval"
            for ref, rk in (("encoder", ("solo", ke, "-", "-", "rank1")), ("icp", ("solo", ICP, "-", "-", "rank1"))):
                R[(f"delta_vs_{ref}", ke, ICP, k, "rank1")] = R[key] - R[rk]
                src[(f"delta_vs_{ref}", ke, ICP, k, "rank1")] = f"hybrid - {ref}, same replicates"
            q = np.repeat(np.arange(n), k)
            npair = len(np.unique(np.minimum(q, order[:, :k].ravel()) * n + np.maximum(q, order[:, :k].ravel())))
            for met, v in (("coppie", npair), ("fraction_coppie", npair / P_ALL), ("ore_core", npair * s_pair / 3600)):
                R[("cost", ke, ICP, k, met)] = np.full(1, float(v))
                src[("cost", ke, ICP, k, met)] = (f"distinct unordered pairs (query, top-k) out of {P_ALL}"
                                                   + (f"; x mean s per pair ({ck['icp_s_per_coppia']['fonte']})"
                                                      if met == "ore_core" else ""))

    label = {k: l for k, _, _, l in ENC}
    label[ICP] = "ICP + Chamfer in mm"
    rows = []
    for (tipo, ke, kv, k, met), x in R.items():
        boot = len(x) > 1
        lo, hi = (float(v) for v in np.percentile(x[1:], [2.5, 97.5])) if boot else ("", "")
        rows.append({"tipo": tipo, "colonna": ke, "metodo": label[ke], "verifier": label.get(kv, "-"), "k": k,
                     "metrica": met, "valore": float(x[0]), "ic_lo": lo, "ic_hi": hi,
                     "replicates": ei.N_BOOT if boot else "", "seme": seed if boot else "",
                     "fonte": src[(tipo, ke, kv, k, met)]})
    EVID.mkdir(parents=True, exist_ok=True)
    with open(EVID / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ck.update(ei.stamp(), seconds=time.time() - t0)
    ei.atomic_json(EVID / "checks.json", ck)
    write_results(rows, ck, seed)
    print(f"[rv_ava] {len(rows)} rows, {time.time() - t0:.0f}s; checks: {json.dumps(ck, default=str)[:3000]}",
          flush=True)


def write_results(rows: list, ck: dict, seed: int) -> None:
    line = {(r["tipo"], r["colonna"], str(r["k"]), r["metrica"]): (i, r) for i, r in enumerate(rows, 2)}
    M = "metrics.csv"

    def c(tipo, col, k, met, sign=False, fmt=None):
        i, r = line[(tipo, col, str(k), met)]
        f = fmt or ("{:+.3f}" if sign else "{:.3f}")
        ci = f" [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]" if r["ic_lo"] != "" else ""
        return f"{f.format(r['valore'])}{ci} ({M}:{i})"

    lab = {k: l for k, _, _, l in ENC}
    L = ["# Encoder recall and retrieve, then verify on Ava-256 (gallery of 999)", "",
         "Generated by `experiments/retrieve_verify/rv_ava.py` (rules in `design notes (not included)`, committed before the numbers). "
         "DESCRIPTIVE, supplementary. Every number carries the row of `metrics.csv`; the `fonte` column says from which "
         "distances.", "",
         "**Caveat.** Neutral faces; the positives are the SAME scan remeshed, downsampled, upsampled or "
         "with noise (`original`, `remesh`, `down8k`, `up60k`, `noisy`), not another acquisition. Task much "
         "easier than FaMoS (different sequences, expressions): the recalls here are an optimistic upper bound for a "
         "real gallery of this size.", "",
         f"{ck['n_mesh']} meshes ({ck['n_soggetti']} subjects x 5 variants), query = every mesh, gallery = the other "
         f"{ck['n_mesh'] - 1}, {ck['positivi_per_query']} positives per query. value [95% CI], {ei.N_BOOT} replicates by "
         f"subject, seed {seed} (that of the Ava-256 test). Paired deltas, positive = hybrid better. All encoders "
         "zero-shot on Ava-256. Primary cell (design notes (not included)): k = 10, open d_F cal. and compact s1234 d_F cal.",
         "", "## Alone", "", "| method | rank-1 | mAP |", "|---|---|---|"]
    for key in [k for k, *_ in ENC] + [ICP]:
        nm = lab.get(key, "ICP + Chamfer in mm (full ICP, all pairs)")
        L.append(f"| {nm} | {c('solo', key, '-', 'rank1')} | {c('solo', key, '-', 'mAP')} |")
    L += ["", "## Encoder recall@k (at least one positive among the first k)", "",
          "| encoder | " + " | ".join(f"k = {k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for ke, *_ in ENC:
        L.append(f"| {lab[ke]} | " + " | ".join(c("recall", ke, k, "recall@k") for k in KS) + " |")
    L += ["", "## Hybrid: encoder top-k, then ICP + Chamfer in mm", "",
          "Registrations = distinct unordered pairs (query, top-k candidate) out of 499,500; core-hours = registrations "
          f"x {ck['icp_s_per_coppia']['media']:.3f} s per pair (mean measured on Ava-256, "
          f"`{ck['icp_s_per_coppia']['fonte']}`, {ck['icp_s_per_coppia']['n']} pairs). Full ICP: "
          f"{c('cost', ICP, ck['n_mesh'] - 1, 'coppie', fmt='{:,.0f}')} pairs, "
          f"{c('cost', ICP, ck['n_mesh'] - 1, 'ore_core', fmt='{:.1f}')} core-hours.", "",
          "| encoder | k | rank-1 | delta vs encoder | delta vs full ICP | registrations | fraction | core-hours |",
          "|---|---|---|---|---|---|---|---|"]
    for ke, *_ in ENC:
        for k in KS:
            star = " **(primary)**" if ke in MAIN and k == 10 else ""
            L.append(f"| {lab[ke]}{star} | {k} | {c('ibrido', ke, k, 'rank1')} | "
                     f"{c('delta_vs_encoder', ke, k, 'rank1', True)} | {c('delta_vs_icp', ke, k, 'rank1', True)} | "
                     f"{c('cost', ke, k, 'coppie', fmt='{:,.0f}')} | {c('cost', ke, k, 'fraction_coppie')} | "
                     f"{c('cost', ke, k, 'ore_core', fmt='{:.2f}')} |")
    s1, op, k_all = "s1234|form_cal", "open|form_cal", ck["n_mesh"] - 1
    L += ["", "## Reading (descriptive)", "",
          f"- The task saturates: compact s1234 d_F cal. alone rank-1 {c('solo', s1, '-', 'rank1')}, mAP "
          f"{c('solo', s1, '-', 'mAP')}; full ICP rank-1 {c('solo', ICP, '-', 'rank1')}. With the positives taken "
          "from the same scan, 999 distractors are not enough to push the positives out of the top places. This "
          "experiment does NOT measure recall@k on a large gallery with realistic positives (another acquisition, "
          "expression): that remains unmeasured.",
          f"- Primary cell, k = 10: open d_F cal. rank-1 {c('ibrido', op, 10, 'rank1')}, against full ICP "
          f"{c('delta_vs_icp', op, 10, 'rank1', True)}; compact s1234 d_F cal. {c('ibrido', s1, 10, 'rank1')}, against "
          f"full ICP {c('delta_vs_icp', s1, 10, 'rank1', True)}.",
          f"- Registrations at k = 10: {c('cost', op, 10, 'fraction_coppie')} (open) and "
          f"{c('cost', s1, 10, 'fraction_coppie')} (compact) of the pairs, "
          f"{c('cost', op, 10, 'ore_core', fmt='{:.2f}')} and {c('cost', s1, 10, 'ore_core', fmt='{:.2f}')} core-hours of "
          f"ICP against {c('cost', ICP, k_all, 'ore_core', fmt='{:.1f}')} for full ICP (without the encoder cost).",
          ""]
    L += ["", "## Consistency checks (design notes (not included))", ""]
    for k, v in ck.items():
        if k.startswith(("icp", "k1_", "k999", "pari", "forza")):
            L.append(f"- `{k}`: `{json.dumps(v)}`")
    L += ["", f"Run: host {ck['host']}, job {ck['job']}, {ck['date']}, {ck['seconds']:.0f} s.", ""]
    (EVID / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

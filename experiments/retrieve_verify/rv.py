#!/usr/bin/env python3
""""Retrieve, then verify" on FaMoS TEST (identity recognition, 150 raw scans): for each query the encoder picks the k
nearest candidates, the verifier (pairwise registration) re-ranks only those. Rules in
``experiments/runs/evidence/retrieve_verify/PLAN.md`` (written and committed before the numbers). DESCRIPTIVE, post hoc.

    v3_work/unified_gt/run.sh experiments/retrieve_verify/rv.py          (rv.sbatch: CPU node, then the figure)

No new distance: the columns are those of ``external_famos_id`` and ``massive_eval/famos_id``
(``ei.load_columns`` unchanged, distances in ``datasets/FAMOS/external_id/eval/dist``). Retrieval, ties and bootstrap are
those of ``ei.evaluate``: ``ei.retrieval`` (applied to a per-query matrix that encodes the hybrid's order) and
``famos_eval.bootstrap_counts(15, 1000, 1234)``, queries weighted by the count of their subject, fixed gallery. Cost at
N = 10,000 with the model of ``cc.py report`` and the mean times of ``cost_comparison/sintesi.csv``.

Outputs in ``experiments/runs/evidence/retrieve_verify/``: ``metrics.csv`` (column ``fonte``), ``checks.json``, ``results.md``
(every number with ``metrics.csv:row``).

Added later (at the end of ``metrics.csv``, rows already cited unchanged): distinct unordered pairs registered
(``coppie_distinte``), mAP ceiling with perfect re-ranking of the top-k (``tetto``), "Reading" section of ``results.md``.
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
for _p in (REPO / "experiments/external_famos_id", REPO / "experiments/cost_comparison"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cc  # noqa: E402  (read only: CORES_REF)
import ei  # noqa: E402  (read only)

EVID = REPO / "experiments/runs/evidence/retrieve_verify"
CCE = REPO / "experiments/runs/evidence/cost_comparison"
MEF = REPO / "experiments/runs/evidence/massive_eval/famos_id"
# (column, encoder, reading): readings fixed in PLAN.md, section 3
ENC = [("factorized_s1234|form", "compact s1234", "d_F c=1"),
       ("factorized_s2345|form", "compact s2345", "d_F c=1"),
       ("massive_open|form_cal", "open", "d_F cal. c=0.2686"),
       ("massive_main|form_cal", "full (IN-DOMAIN)", "d_F cal. c=0.4258")]
ENC_C1 = [("massive_open|form", "open", "d_F c=1"), ("massive_main|form", "full (IN-DOMAIN)", "d_F c=1")]  # control
VER = [("icp|mm", "ICP + Chamfer in mm"), ("now_metrical|mm", "NoW metrical (detector)")]
KS = (1, 3, 5, 10, 20)
K_ALL = 149                                               # whole gallery: control, hybrid = full verifier
N_COST = 10_000
# rows already published for the encoder and the verifiers alone (control)
PUB = {**{k: ei.EVID / "metrics.csv" for k in ("factorized_s1234|form", "factorized_s2345|form", "icp|mm",
                                               "now_metrical|mm")},
       **{k: MEF / "metrics.csv" for k in ("massive_open|form_cal", "massive_main|form_cal", "massive_open|form",
                                           "massive_main|form")}}


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def load() -> tuple[dict, np.ndarray, dict]:
    """{column: symmetric n x n matrix} with ``ei.load_columns`` (non-finite -> +inf), subject per scan."""
    keys = [k for k, *_ in ENC + ENC_C1 + VER]
    ei.CKPT = {**ei.CKPT, "massive_main": None, "massive_open": None}   # load_columns uses only the names
    ei.COLUMNS = [(k, k, "", False) for k in keys]
    cols, it, failed = ei.load_columns("eval")
    names = sorted({x for x, _, _ in it})
    subj = np.asarray([names.index(x) for x, _, _ in it])
    n = len(it)
    iu, ju = ei.pairs(n)
    D = {}
    for k in keys:
        D[k] = np.zeros((n, n))
        D[k][iu, ju] = D[k][ju, iu] = cols[k]
    return D, subj, failed


def enc_order(De: np.ndarray) -> np.ndarray:
    """Per query, the gallery (the other n - 1) in the encoder's order: distance, ties broken by index (ei.retrieval)."""
    n = len(De)
    out = np.empty((n, n - 1), np.int64)
    for q in range(n):
        g = np.delete(np.arange(n), q)
        out[q] = g[np.lexsort((g, De[q, g]))]
    return out


def hybrid(order: np.ndarray, Dv: np.ndarray, k: int) -> np.ndarray:
    """Per-query matrix to pass to ``ei.retrieval``: verifier distance on the encoder's top-k, then the others
    in the encoder's order (finite maximum of the verifier + 1 + position). Verifier all finite (main)."""
    Dh = np.zeros_like(Dv)
    big = Dv[np.isfinite(Dv)].max() + 1.0
    for q in range(len(Dv)):
        top, rest = order[q, :k], order[q, k:]
        Dh[q, top] = Dv[q, top]
        Dh[q, rest] = big + np.arange(len(rest))
    return Dh


def costs() -> tuple[list, dict]:
    """Cost at N = N_COST with the model of ``cc.py report`` (means per mesh and per pair, measured comparison block):
    encoder + k N ICP registrations, against ICP on all pairs. Rows: (k, cpu core-s, gpu s, source)."""
    with open(CCE / "sintesi.csv", newline="") as fh:
        syn = list(enumerate(csv.DictReader(fh), 2))

    def mean_of(m, lv, ph, grp="tutti"):
        hit = [(i, r) for i, r in syn if (r["method"], r["level"], r["phase"], r["group"]) == (m, lv, ph, grp)]
        if len(hit) > 1:
            raise SystemExit(f"sintesi.csv: more than one row for {m} {lv} {ph} {grp}")
        return (float(hit[0][1]["mean"]), f"{rel(CCE / 'sintesi.csv')}:{hit[0][0]}") if hit else (0.0, None)

    N = N_COST
    v = {"enc_mesh_cpu": mean_of("nostro", "mesh", "totale_cpu"), "enc_mesh_gpu": mean_of("nostro", "mesh", "totale_gpu"),
         "enc_cmp_cpu": mean_of("nostro", "blocco", "totale_cpu", f"N={N}"),
         "icp_mesh_cpu": mean_of("icp", "mesh", "totale_cpu"), "icp_mesh_gpu": mean_of("icp", "mesh", "totale_gpu"),
         "icp_pair_cpu": mean_of("icp", "coppia", "totale_cpu"), "icp_pair_gpu": mean_of("icp", "coppia", "totale_gpu")}
    x = {k: a for k, (a, _) in v.items()}
    src = "; ".join(f"{k} {s}" for k, (_, s) in v.items() if s)
    enc = (N * x["enc_mesh_cpu"] + x["enc_cmp_cpu"], N * x["enc_mesh_gpu"])
    icp_mesh = (N * x["icp_mesh_cpu"], N * x["icp_mesh_gpu"])
    rows = [("encoder", 0, *enc, src)]
    for k in KS:
        rows.append(("ibrido", k, enc[0] + icp_mesh[0] + k * N * x["icp_pair_cpu"],
                     enc[1] + icp_mesh[1] + k * N * x["icp_pair_gpu"], src))
    P = N * (N - 1) / 2
    rows.append(("icp_completo", N - 1, icp_mesh[0] + P * x["icp_pair_cpu"], icp_mesh[1] + P * x["icp_pair_gpu"], src))
    # control: encoder and full ICP recomputed = rows of scale.csv
    with open(CCE / "scale.csv", newline="") as fh:
        sc = {(int(r["N"]), r["method"]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2)}
    ck = {}
    for name, m in (("encoder", "nostro"), ("icp_completo", "icp")):
        i, r = sc[(N, m)]
        got = next(rw for rw in rows if rw[0] == name)
        ck[name] = {"scala_csv": f"{rel(CCE / 'scale.csv')}:{i}",
                    "cpu_rel_diff": abs(got[2] - float(r["cpu_core_s"])) / float(r["cpu_core_s"]),
                    "gpu_abs_diff": abs(got[3] - float(r["gpu_s"]))}
    return rows, ck


def main() -> None:
    import famos_eval as fe
    t0 = time.time()
    D, subj, failed = load()
    for k, _ in VER:
        if failed[k]:
            raise SystemExit(f"{k}: {failed[k]} non-finite pairs (hybrid() needs a finite verifier)")
    n, ns = len(subj), len(set(subj))
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, ei.BOOT_SEED)])
    wq = counts[:, subj].astype(np.float64)

    def W(x):                                             # (1 + N_BOOT,): point and replicates
        return (wq @ x) / wq.sum(1)

    dist_src = {k: f"datasets/FAMOS/external_id/eval/dist/{k.split('|')[0]}.npz D_{k.split('|')[1]}" for k in D}
    R, src, per_q, ck = {}, {}, {}, {"n_scans": n, "n_soggetti": ns, "coppie_non_finite": failed}
    # verifiers and encoders alone
    for k, *_ in VER + ENC + ENC_C1:
        r1, ap = ei.retrieval(D[k], subj)
        per_q[k] = (r1, ap)
        for met, x in (("rank1", r1), ("mAP", ap)):
            R[("solo", k, "-", "-", met)] = W(x)
            src[("solo", k, "-", "-", met)] = f"{dist_src[k]}; ei.retrieval"
    # added later (at the end of metrics.csv: the rows already cited do not move): distinct unordered
    # pairs registered by the hybrid and mAP ceiling with perfect re-ranking of the top-k
    Dperf = (subj[:, None] != subj[None, :]).astype(np.float64)
    P_ALL = n * (n - 1) // 2
    extra, ex_src, n_pairs = {}, {}, {}
    for ke, *_ in ENC:
        order = enc_order(D[ke])
        gen = subj[order] == subj[:, None]
        De = D[ke]
        ck[f"pari_al_minimo|{ke}"] = int(sum((De[q, order[q]] == De[q, order[q, 0]]).sum() > 1 for q in range(n)))
        for k in KS + (K_ALL,):
            R[("recall", ke, "-", k, "recall@k")] = W(gen[:, :k].any(1).astype(np.float64))
            src[("recall", ke, "-", k, "recall@k")] = f"{dist_src[ke]}; order of ei.retrieval"
            q = np.repeat(np.arange(n), k)
            n_pairs[(ke, k)] = len(np.unique(np.minimum(q, order[:, :k].ravel()) * n + np.maximum(q, order[:, :k].ravel())))
            extra[("coppie_distinte", ke, "-", k, "fraction_coppie_distinte")] = np.full(1, n_pairs[(ke, k)] / P_ALL)
            ex_src[("coppie_distinte", ke, "-", k, "fraction_coppie_distinte")] = \
                f"{n_pairs[(ke, k)]} distinct unordered pairs (query, top-k) / {P_ALL}"
            r1p, app = ei.retrieval(hybrid(order, Dperf, k), subj)
            extra[("tetto", ke, "-", k, "mAP")] = W(app)
            ex_src[("tetto", ke, "-", k, "mAP")] = f"{dist_src[ke]} (top-k) + perfect re-ranking (same person first); ei.retrieval"
            ck[f"tetto_rank1_uguale_recall|{ke}|k{k}"] = float(np.abs(W(r1p) - R[("recall", ke, "-", k, "recall@k")]).max())
        if n_pairs[(ke, K_ALL)] != P_ALL:
            raise SystemExit(f"{ke}: k = {K_ALL} covers {n_pairs[(ke, K_ALL)]} pairs, expected {P_ALL}")
        for kv, _ in VER:
            for k in KS + (K_ALL,):
                r1, ap = ei.retrieval(hybrid(order, D[kv], k), subj)
                if k == K_ALL:
                    ck[f"k149_uguale_al_verifier|{ke}|{kv}"] = float(max(np.abs(r1 - per_q[kv][0]).max(),
                                                                            np.abs(ap - per_q[kv][1]).max()))
                if k == 1:
                    ck[f"k1_uguale_all_encoder|{ke}|{kv}"] = float(max(np.abs(r1 - per_q[ke][0]).max(),
                                                                       np.abs(ap - per_q[ke][1]).max()))
                for met, x in (("rank1", r1), ("mAP", ap)):
                    key = ("ibrido", ke, kv, k, met)
                    R[key] = W(x)
                    src[key] = f"{dist_src[ke]} (top-k) + {dist_src[kv]} (re-ranking); ei.retrieval"
                    for ref, rk in (("encoder", ("solo", ke, "-", "-", met)), ("verifier", ("solo", kv, "-", "-", met))):
                        dk = ("delta_vs_" + ref, ke, kv, k, met)
                        R[dk] = R[key] - R[rk]
                        src[dk] = "hybrid - " + ref + ", same replicates"

    # control against the published rows (point and CI)
    for k, path in PUB.items():
        with open(path, newline="") as fh:
            pub = {(r["colonna"], r["metrica"]): (i, r) for i, r in enumerate(csv.DictReader(fh), 2)}
        for met in ("rank1", "mAP"):
            i, r = pub[(k, met)]
            x = R[("solo", k, "-", "-", met)]
            lo, hi = np.percentile(x[1:], [2.5, 97.5])
            ck[f"published|{k}|{met}"] = {"fonte": f"{rel(path)}:{i}", "valore": float(r["valore"]),
                                           "max_abs": float(max(abs(x[0] - float(r["valore"])),
                                                                abs(lo - float(r["ic_lo"])), abs(hi - float(r["ic_hi"]))))}

    label = {k: f"{e}, {l}" for k, e, l in ENC + ENC_C1}
    label.update({k: l for k, l in VER})
    rows = []
    for (tipo, ke, kv, k, met), x in R.items():
        lo, hi = np.percentile(x[1:], [2.5, 97.5])
        rows.append({"tipo": tipo, "colonna": ke, "metodo": label[ke], "verifier": label.get(kv, "-"), "k": k,
                     "metrica": met, "valore": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi),
                     "replicates": ei.N_BOOT, "seme": ei.BOOT_SEED, "fonte": src[(tipo, ke, kv, k, met)]})
    for k in KS + (K_ALL,):
        rows.append({"tipo": "fraction", "colonna": "-", "metodo": "-", "verifier": "-", "k": k,
                     "metrica": "registrations_per_query / 149", "valore": k / (n - 1), "ic_lo": "", "ic_hi": "",
                     "replicates": "", "seme": "", "fonte": "k / 149"})
    crow, ck["cost"] = costs()
    full = next(r for r in crow if r[0] == "icp_completo")
    wall_full = full[2] / cc.CORES_REF + full[3]
    for name, k, cpu, gpu, s in crow:
        wall = cpu / cc.CORES_REF + gpu
        for met, x in (("cpu_ore_core", cpu / 3600), ("gpu_ore", gpu / 3600), ("muro_ore_16core_1gpu", wall / 3600),
                       ("muro_rapporto_vs_icp_completo", wall / wall_full)):
            rows.append({"tipo": f"cost_N{N_COST}", "colonna": name, "metodo": name, "verifier": "icp|mm",
                         "k": k, "metrica": met, "valore": x, "ic_lo": "", "ic_hi": "", "replicates": "", "seme": "",
                         "fonte": f"{s}; model of cc.py report (core-s / {cc.CORES_REF} + GPU s)"})
    for (tipo, ke, kv, k, met), x in extra.items():
        lo, hi = np.percentile(x[1:], [2.5, 97.5]) if len(x) > 1 else ("", "")
        rows.append({"tipo": tipo, "colonna": ke, "metodo": label[ke], "verifier": kv, "k": k, "metrica": met,
                     "valore": float(x[0]), "ic_lo": lo if lo == "" else float(lo), "ic_hi": hi if hi == "" else float(hi),
                     "replicates": ei.N_BOOT if len(x) > 1 else "", "seme": ei.BOOT_SEED if len(x) > 1 else "",
                     "fonte": ex_src[(tipo, ke, kv, k, met)]})
    EVID.mkdir(parents=True, exist_ok=True)
    with open(EVID / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ck.update(ei.stamp(), seconds=time.time() - t0)
    ei.atomic_json(EVID / "checks.json", ck)
    write_results(rows, ck)
    print(f"[rv] {len(rows)} rows, {time.time() - t0:.0f}s; checks: {json.dumps(ck, default=str)[:2000]}", flush=True)


def write_results(rows: list, ck: dict) -> None:
    line = {(r["tipo"], r["colonna"], r["verifier"], str(r["k"]), r["metrica"]): (i, r) for i, r in enumerate(rows, 2)}
    M = "metrics.csv"
    lab = {k: l for k, l in VER}

    def c(tipo, col, ver, k, met, sign=False):
        i, r = line[(tipo, col, ver, str(k), met)]
        f = "{:+.3f}" if sign else "{:.3f}"
        ci = f" [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]" if r["ic_lo"] != "" else ""
        return f"{f.format(r['valore'])}{ci} ({M}:{i})"

    L = ["# Retrieve, then verify on FaMoS TEST (identity recognition)", "",
         "Generated by `experiments/retrieve_verify/rv.py` (rules in `PLAN.md`, committed before the numbers). DESCRIPTIVE, post "
         "hoc, on distances already computed (`external_famos_id`, `massive_eval/famos_id`). Every number carries the row of "
         "`metrics.csv` it comes from; the `fonte` column of `metrics.csv` says from which distances or times.", "",
         f"150 scans, 15 subjects, gallery = the other 149. value [95% CI], {ei.N_BOOT} replicates by subject, "
         f"seed {ei.BOOT_SEED}. Deltas paired on the same replicates, positive = hybrid better. 'full' is IN-DOMAIN on "
         "FaMoS (74 TRAIN persons seen; none of TEST).", "",
         "## Alone", "", "| method | rank-1 | mAP |", "|---|---|---|"]
    for k, e, l in ENC + ENC_C1:
        L.append(f"| {e}, {l}{' (control)' if (k, e, l) in ENC_C1 else ''} | {c('solo', k, '-', '-', 'rank1')} | "
                 f"{c('solo', k, '-', '-', 'mAP')} |")
    for k, l in VER:
        L.append(f"| {l} (full verifier, k = 149) | {c('solo', k, '-', '-', 'rank1')} | {c('solo', k, '-', '-', 'mAP')} |")
    L += ["", "## Encoder recall@k (the same person among the first k)", "",
          "| encoder | " + " | ".join(f"k = {k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for k, e, l in ENC:
        L.append(f"| {e}, {l} | " + " | ".join(c("recall", k, "-", kk, "recall@k") for kk in KS) + " |")
    L += ["", "## Distinct registrations and mAP ceiling (added later)", "",
          "Fraction of registrations = distinct UNORDERED pairs (query, top-k candidate) / 11,175 pairs: the "
          "full registration does 11,175 of them, not 150 x 149; (q, g) and (g, q) are counted once. It lies between k / 149 and "
          "2k / 149. mAP ceiling = mAP of the hybrid with a perfect verifier on the top-k (same person first, the "
          "others after in the encoder's order): bounded by the positives the encoder leaves outside the top-k. With the "
          "perfect verifier rank-1 is recall@k (check `tetto_rank1_uguale_recall`).", "",
          "| encoder | " + " | ".join(f"k = {k}: pair fraction | k = {k}: mAP ceiling" for k in KS) + " |",
          "|---|" + "---|---|" * len(KS)]
    for k, e, l in ENC:
        L.append(f"| {e}, {l} | " + " | ".join(
            f"{c('coppie_distinte', k, '-', kk, 'fraction_coppie_distinte')} | {c('tetto', k, '-', kk, 'mAP')}"
            for kk in KS) + " |")
    for kv, lv in VER:
        L += ["", f"## Hybrid: encoder top-k, then {lv}{' (primary)' if kv == 'icp|mm' else ' (secondary)'}", "",
              "Fraction of registrations per query = k / 149: " + ", ".join(
                  f"k = {k}: {c('fraction', '-', '-', k, 'registrations_per_query / 149')}" for k in KS) +
              ". On the total of pairs what counts is the fraction of distinct pairs (previous section).", "",
              f"| encoder | k | rank-1 | delta rank-1 vs encoder | delta rank-1 vs {lv} | mAP | delta mAP vs encoder | "
              f"delta mAP vs {lv} |", "|---|---|---|---|---|---|---|---|"]
        for ke, e, l in ENC:
            for k in KS:
                L.append(f"| {e}, {l} | {k} | {c('ibrido', ke, lab[kv], k, 'rank1')} | "
                         f"{c('delta_vs_encoder', ke, lab[kv], k, 'rank1', True)} | "
                         f"{c('delta_vs_verifier', ke, lab[kv], k, 'rank1', True)} | {c('ibrido', ke, lab[kv], k, 'mAP')} | "
                         f"{c('delta_vs_encoder', ke, lab[kv], k, 'mAP', True)} | "
                         f"{c('delta_vs_verifier', ke, lab[kv], k, 'mAP', True)} |")
    tc = next(t for t in {r["tipo"] for r in rows} if t.startswith("cost"))
    L += ["", f"## Estimated cost at N = {N_COST:,} meshes (EXTRAPOLATION from the measured times of `cost_comparison`)", "",
          "Encoder per mesh + vector comparisons over all pairs (block measured at N = 10,000) + ICP loading "
          "per mesh + k N ICP registrations (upper bound); full ICP = N(N-1)/2 pairs. Wall-clock time = core-s / "
          f"{cc.CORES_REF} + GPU s. Times measured on HIFI3D, not on the FaMoS patches: order of magnitude. Sources in "
          "`metrics.csv`, column `fonte`.", "",
          "| pipeline | CPU (core-hours) | GPU (hours) | wall-clock (hours), 16 cores + 1 GPU | x full ICP |", "|---|---|---|---|---|"]
    for name, k in [("encoder", 0)] + [("ibrido", k) for k in KS] + [("icp_completo", N_COST - 1)]:
        nm = {"encoder": "encoder alone", "ibrido": f"hybrid, k = {k}", "icp_completo": "ICP on all pairs"}[name]
        L.append(f"| {nm} | " + " | ".join(c(tc, name, "icp|mm", k, m) for m in
                                          ("cpu_ore_core", "gpu_ore", "muro_ore_16core_1gpu",
                                           "muro_rapporto_vs_icp_completo")) + " |")
    s1, op, ic = "factorized_s1234|form", "massive_open|form_cal", "ICP + Chamfer in mm"
    L += ["", "## Reading (added later; descriptive)", "",
          "- The PLAN did not fix a primary cell; two cells are reported, k = 10 with ICP mm. open d_F cal.: rank-1 "
          f"{c('ibrido', op, ic, 10, 'rank1')}, against full ICP {c('delta_vs_verifier', op, ic, 10, 'rank1', True)}. "
          f"compact s1234 d_F c=1 (the paper's model): rank-1 {c('ibrido', s1, ic, 10, 'rank1')}, against full ICP "
          f"{c('delta_vs_verifier', s1, ic, 10, 'rank1', True)}; at k = 20 "
          f"{c('delta_vs_verifier', s1, ic, 20, 'rank1', True)}. The tie with ICP holds for open, not for the "
          "compact at k = 10.",
          f"- Registrations at k = 10: {c('coppie_distinte', op, '-', 10, 'fraction_coppie_distinte')} (open) and "
          f"{c('coppie_distinte', s1, '-', 10, 'fraction_coppie_distinte')} (compact s1234) of the pairs, not k / 149 = "
          f"{c('fraction', '-', '-', 10, 'registrations_per_query / 149')}.",
          "- The mAP drop with respect to full ICP comes mostly from the recall of the positives in the top-k, not from the "
          f"verifier: at k = 10 the ceiling with perfect re-ranking is {c('tetto', op, '-', 10, 'mAP')} (open) and "
          f"{c('tetto', s1, '-', 10, 'mAP')} (compact s1234), already below the mAP of full ICP "
          f"{c('solo', 'icp|mm', '-', '-', 'mAP')}; the hybrid with ICP gets {c('ibrido', op, ic, 10, 'mAP')} and "
          f"{c('ibrido', s1, ic, 10, 'mAP')}.",
          "- Gallery of 149 scans (15 persons): k / 149 and recall@k do not say how the encoder behaves at large "
          "N, where the cost saving matters. On Ava-256 (1,000 meshes, `ava_gallery/`) the task saturates "
          "(positives = the same scan remeshed; encoder and ICP close to 1): recall@k on a large gallery with "
          "realistic positives remains unmeasured. The cost at N = 10,000 above remains an extrapolation.", ""]
    L += ["", "## Consistency checks (PLAN.md, section 7)", ""]
    for k, v in ck.items():
        if k.startswith(("k149", "k1_", "pari", "published", "cost", "coppie", "tetto")):
            L.append(f"- `{k}`: `{json.dumps(v)}`")
    L += ["", f"Run: host {ck['host']}, job {ck['job']}, {ck['date']}.", ""]
    (EVID / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

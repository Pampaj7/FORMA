#!/usr/bin/env python3
"""End-to-end cost of FORMA on the 150 evaluated FaMoS patches (POST HOC, descriptive), with the MEASURED pipeline of
``experiments/point_variants/dgcnn/e2e.py`` (imported, unchanged: same per-mesh steps, one process, phases in series).

    experiments/run.sh forma_famos.py check                                   (reproduces the 48.6 min of FORMA-Open + ICP, Tab. 4)
    experiments/run.sh forma_famos.py stage --work W                          (not timed: patches -> W/in, synthetic ->
                                                                       W/synth/in, counts)
    EXPERIMENTS_NV=--nv experiments/run.sh forma_famos.py run --config dgcnn_compact|dgcnn_open [--set synth] --work W --out O
    EXPERIMENTS_NV=--nv VENV=.venv_e10 experiments/run.sh forma_famos.py run --config dn_open|dn_compact [--set synth] --work W --out O
    experiments/run.sh forma_famos.py report --work W                         (forma_famos.sbatch: everything in one job)

**Mesh**: the 150 patches of ``ei.items("eval")`` (``datasets/FAMOS/external_id/eval/npz``, mm, canonical frame of the template
T7: u = 1, R = I, ``global_v3.EXTRA_FRAMES["famos"]``), the same as Tab. 4 and supp:tab:retrieve_ext and the same on which
the expressive fits are projected. The common preparation (render, landmarks, crop) stays out, as for the fits. In addition the
10,000 synthetic meshes of ``e2e.stage`` (``--set synth``), with the same projection rule.
**Configurations** (``run``): ``e2e.dgcnn`` with the checkpoint of ``DG_OPEN_CAL`` (FORMA-DGCNN-Open s1234) or with the
default one of e2e (FORMA-DGCNN Compact s1234, the row of Tab. 4); ``e2e.dn`` with the checkpoint of FORMA-Open
(``massive_eval/calib/open.json``) and its c, or with the default one (FORMA-Compact, the synthetic measurement of the paper). The
substitutions are only on the names of the module (``SOURCES``, ``frame``, ``DG_CKPT_CAL``, ``cc.CKPT``, ``c_paper``,
``finish``, which after the stopwatch also saves the per-mesh times of the phases): stopwatch and phases are those of e2e.
**Projection** to 10^4 meshes (``report``, ``rule``): fixed cost + steady-state rate. Per phase, rate = mean per mesh after the
first ``N0`` meshes of the process (slope of the cumulative time between mesh N0 and the last), fixed cost = time of the first
N0 - N0 x rate; the rest outside the phases goes into the rate (rest / N). Projection = startup + scale table + fixed +
10^4 x rate + pairs at 10^4 (measured on the synthetic meshes of the same job). On 10^4 measured meshes the rule returns the
wall-clock time (identity), so it does not change 41.6 and 1.25 min. Hybrid = projection + rigid ICP verification of App. cost
(``cost_e2e/cpu/scale_inputs.json``). FaMoS: median of 3 runs after a warm-up, each a new process;
synthetic: one measurement per configuration, as job <job>. Only aggregates in the files: latents and patches stay in
``W`` (/tmp of the job).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path[:0] = [str(REPO / "experiments/point_variants/dgcnn"), str(HERE.parent / "cost_e2e")]
import e2e  # noqa: E402  (T_START of the stopwatch: first heavy import of the process, as in e2e)

import numpy as np  # noqa: E402

EV = REPO / "experiments/runs/evidence"
OPEN_CAL = EV / "massive_eval/calib/open.json"                 # FORMA-Open: checkpoint and c
DG_OPEN_CAL = REPO / "experiments/runs/massive_release/release_open_dgcnn_geom/dev_eval_native/calib_e230.json"
CONFIGS = {"dgcnn_compact": "dgcnn", "dgcnn_open": "dgcnn", "dn_open": "dn", "dn_compact": "dn"}
FAMOS = ("dgcnn_compact", "dgcnn_open", "dn_open")
SYNTH = ("dgcnn_compact", "dn_compact")                        # the configurations of the synthetic measurement <job>
# latents already computed on the same patches (check, not timed)
Z_REF = {"dgcnn_compact": REPO / "datasets/FAMOS/external_id/eval/emb/dgcnn_s1234.npz",
         "dgcnn_open": EV / "dgcnn_open/famos_id/dgcnnopen_s1234.npz",
         "dn_open": REPO / "datasets/FAMOS/external_id/eval/emb/massive_open.npz"}
GPU_PHASES = {"dn": ("operatori_gpu", "trasferimento", "forward"),                 # as cost_e2e/cpu/forma_e2e.json
              "dgcnn": ("trasferimento", "centratura", "campionamento", "forward")}
N_PROJ = 10_000
N0 = 10                                                        # first meshes of the process in the fixed cost (fixed in advance)
N0_SENS = (1, 5, 10, 30, 50)
REPS = int(os.environ.get("FF_REPS", "3"))                     # timed runs after the warm-up r0


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def check(_a=None) -> dict:
    """48.6 min of FORMA-Open + rigid ICP (Tab. 4) from the saved components, with the formula of App. cost / cost_rows.py."""
    fe, sc = load(HERE.parent / "cost_e2e/cpu/forma_e2e.json"), load(HERE.parent / "cost_e2e/cpu/scale_inputs.json")
    ck = load(EV / "posthoc/retrieve_ext/checks.json")["cost"]
    verify = (N_PROJ * ck["icp_s_per_mesh"] + 10 * N_PROJ * ck["icp_s_per_coppia"]) / 16     # rv_ext.costs, k = 10
    icp, dn, dg = sc["icp_all_pairs_wall_s"], fe["dn"]["wall_s"], fe["dgcnn"]["wall_s"]
    out = {"dn_s": dn, "dgcnn_s": dg, "verifica_icp_s": sc["rigid_icp_verification_s"], "verifica_ricomposta_s": verify,
           "icp_tutte_le_coppie_s": icp, "open_ibrido_s": dn + sc["rigid_icp_verification_s"],
           "open_ibrido_min": (dn + sc["rigid_icp_verification_s"]) / 60,
           "fattori": {"open": icp / dn, "open_ibrido": icp / (dn + sc["rigid_icp_verification_s"]), "dgcnn": icp / dg,
                       "dgcnn_ibrido": icp / (dg + sc["rigid_icp_verification_s"])},
           "paper": "Tab. 4: 41.6 min / 83x, + ICP 48.6 min / 71x; DGCNN 1.3 min / 2763x, + ICP 8.2 min / 420x",
           "note": "DGCNN: 75.0 s = 1.2500 min (1.2 with %.1f; the paper prints 1.3): factors verified, not the cell"}
    out["ok"] = bool("%.1f" % out["open_ibrido_min"] == "48.6" and round(out["fattori"]["open_ibrido"]) == 71
                     and "%.1f" % (dn / 60) == "41.6" and round(out["fattori"]["open"]) == 83
                     and round(out["fattori"]["dgcnn"]) == 2763 and round(out["fattori"]["dgcnn_ibrido"]) == 420
                     and "%.1f" % ((dg + verify) / 60) == "8.2" and abs(verify - sc["rigid_icp_verification_s"]) < 1e-6)
    print("[ff] check " + json.dumps(out), flush=True)
    if not out["ok"]:
        raise SystemExit("[ff] check: 48.6 min NOT reproduced")
    return out


def stats(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"n": int(len(x)), "mediana": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "min": float(x.min()), "max": float(x.max())}


def stage(a) -> None:
    """Patches in W/in and W/items.json (domain famos, label = sequence), synthetic meshes in W/synth (``e2e.stage``);
    counts of vertices and faces of the patches, of the raw scans they are cut from and of the synthetic meshes (aggregates)."""
    sys.path[:0] = [str(REPO / "experiments/external_famos_id"), str(REPO / "v2_work/potential")]
    import ei
    from potential_operators import load_mesh
    it, raw = ei.items("eval"), ei.raw_of("eval")
    n = int(os.environ.get("FF_N", len(it)))                   # trial: small FF_N
    (a.work / "in").mkdir(parents=True, exist_ok=True)
    rows, cnt = [], {k: [] for k in ("patch_v", "patch_f", "raw_v", "raw_f", "synth_v", "synth_f")}
    for (_, seq, p), r in list(zip(it, raw))[:n]:
        shutil.copyfile(p, a.work / "in" / p.name)
        rows.append({"name": p.name, "domain": "famos", "label": seq})
        V, F = load_mesh(p)
        Vr, Fr = ei.fc.read_obj(r)
        for k, x in (("patch_v", V), ("patch_f", F), ("raw_v", Vr), ("raw_f", Fr)):
            cnt[k].append(len(x))
    (a.work / "items.json").write_text(json.dumps(rows))
    sw = a.work / "synth"                                      # the same 10,000 meshes of the synthetic measurement
    e2e.stage(argparse.Namespace(work=sw))
    for r in e2e.items(sw):
        V, F = load_mesh(sw / "in" / r["name"])
        cnt["synth_v"].append(len(V))
        cnt["synth_f"].append(len(F))
    (a.work / "counts.json").write_text(json.dumps({k: stats(v) for k, v in cnt.items()}, indent=1))
    print(f"[ff] stage: {len(rows)} patches, {len(cnt['synth_v'])} synthetic", flush=True)


def famos_frame(dom: str):
    """As ``e2e.frame`` for the domain of the patches, which ``frames.json`` of E12 does not have (``global_v3.EXTRA_FRAMES``)."""
    import global_v3
    return float(global_v3.EXTRA_FRAMES[dom]["u"]), global_v3.rotations()[dom]


def run(a) -> None:
    if a.out.resolve() == HERE:                                # e2e.finish writes the latents in --out
        raise SystemExit("[ff] run: --out outside the evidence (latents of real people)")
    if a.set == "famos":
        e2e.SOURCES = {"famos": None}                          # e2e calls frame() for every key
        e2e.frame = famos_frame
    if a.config == "dgcnn_open":
        e2e.DG_CKPT_CAL = DG_OPEN_CAL
    if a.config == "dn_open":
        sys.path.insert(0, str(e2e.EXPERIMENTS / "cost_comparison"))  # the same module that e2e.dn imports
        import cc
        cal = load(OPEN_CAL)
        cc.CKPT = REPO / cal["checkpoint"]
        e2e.c_paper = lambda _cc: float(cal["c_median"])
    fin = e2e.finish

    def finish(a, step, Z, ck, c, phases, t_avvio, extra):    # per-mesh times saved AFTER the stopwatch of e2e
        fin(a, step, Z, ck, c, phases, t_avvio, extra)
        np.savez(a.out / "per_mesh.npz", **{k: np.asarray(v, np.float64) for k, v in phases.items()})

    e2e.finish = finish
    {"dgcnn": e2e.dgcnn, "dn": e2e.dn}[CONFIGS[a.config]](a)


def z_check(Z: np.ndarray, names: list, ref: Path) -> dict:
    """Latents of this pipeline against those already computed on the same patches: maximum difference and correlation of
    the uncalibrated d_P (Euclidean distance between the u) over all pairs i < j."""
    with np.load(ref) as z:
        R = dict(zip(z["names"].astype(str), np.asarray(z["Z"], np.float64)))
    Zr = np.stack([R[Path(n).stem] for n in names])
    iu, ju = np.triu_indices(len(Z), 1)
    d = lambda X: np.linalg.norm(X[iu, 1:] - X[ju, 1:], axis=1)  # noqa: E731
    return {"max_abs": float(np.max(np.abs(Z - Zr))), "mediana_abs": float(np.median(np.abs(Z - Zr))),
            "pearson_dP": float(np.corrcoef(d(Z), d(Zr))[0, 1]), "riferimento": str(ref.relative_to(REPO))}


def rule(j: dict, pm: dict, step: str, coppie: float, n0: int = N0) -> dict:
    """Fixed cost + steady-state rate (module docstring) of a measurement: ``j`` = json of e2e, ``pm`` = per-mesh times."""
    per = {k: np.asarray(v) for k, v in pm.items() if k != "tabella_scala"}
    once = float(np.sum(pm.get("tabella_scala", 0.0)))         # scale table: once per process
    n = len(per[next(iter(per))])
    rest = j["a_muro_s"] - j["avvio_s"] - j["coppie_s"] - once - sum(float(v.sum()) for v in per.values())
    rate = {k: float(v[n0:].mean()) for k, v in per.items()}
    fixed = {k: float(v[:n0].sum()) - n0 * rate[k] for k, v in per.items()}
    tot = lambda ks: sum(fixed[k] + N_PROJ * rate[k] for k in ks)  # noqa: E731
    gpu = tot(GPU_PHASES[step])
    proj = j["avvio_s"] + once + tot(per) + N_PROJ * rest / n + coppie
    T = sum(per.values())
    return {"proiezione_1e4_s": proj, "avvio_s": j["avvio_s"], "fixed_s": sum(fixed.values()) + once,
            "tasso_per_mesh_s": sum(rate.values()) + rest / n, "resto_per_mesh_s": rest / n, "fasi_gpu_1e4_s": gpu,
            "fasi_cpu_1e4_s": proj - gpu - j["avvio_s"] - coppie, "tasso_fasi_s": rate,
            "media_semplice_per_mesh_s": (j["a_muro_s"] - j["avvio_s"] - j["coppie_s"]) / n,
            "mediana_per_mesh_dopo_n0_s": float(np.median(T[n0:])), "prime_20_mesh_ms": (1e3 * T[:20]).tolist(),
            "a_muro_s": j["a_muro_s"], "coppie_s": j["coppie_s"], "n_mesh": n, "job": j["env"]["job"],
            "host": j["env"]["host"]}


def measured(d: Path, step: str) -> tuple:
    with np.load(d / "per_mesh.npz") as z:
        return load(d / f"{step}.json"), {k: z[k] for k in z.files}


def med(reps: list, key: str) -> float:
    return float(np.median([r[key] for r in reps]))


def report(a) -> None:
    import cost_rows as cr                                     # cost_e2e: formats of the rows (read only)
    sc = load(HERE.parent / "cost_e2e/cpu/scale_inputs.json")
    fe = load(HERE.parent / "cost_e2e/cpu/forma_e2e.json")     # <job>: the synthetic times of the paper
    icp, verify = sc["icp_all_pairs_wall_s"], sc["rigid_icp_verification_s"]
    res = {"label": "POST HOC, descriptive", "controllo_48_6": check(), "conteggi": load(a.work / "counts.json"),
           "protocol": __doc__.split("**Mesh**")[1].strip(), "N0": N0, "sintetiche": {}, "config": {}}
    coppie = {}
    for cfg in SYNTH:                                          # one measurement on 10^4: the rule must give the wall clock
        step = CONFIGS[cfg]
        j, pm = measured(a.work / "synth_run" / cfg, step)
        r = rule(j, pm, step, j["coppie_s"])
        coppie[step] = j["coppie_s"]
        paper = fe[step]["wall_s"]
        r.update(identita_rel=abs(r["proiezione_1e4_s"] / j["a_muro_s"] - 1), paper_1125452_s=paper,
                 scarto_dal_paper_rel=j["a_muro_s"] / paper - 1, controllo_coppie=j["controllo_coppie"])
        if j["n_mesh"] == N_PROJ and r["identita_rel"] > 1e-9:
            raise SystemExit(f"[ff] {cfg}: the rule does not return the synthetic wall clock ({r['identita_rel']})")
        res["sintetiche"][cfg] = r
    for cfg in FAMOS:
        step = CONFIGS[cfg]
        ms = [measured(a.work / f"r{k}" / cfg, step) for k in range(REPS + 1)]
        reps = [rule(j, pm, step, coppie[step]) for j, pm in ms]
        t = reps[1:]                                           # r0 = warm-up
        with np.load(a.work / "r1" / cfg / f"Z_{step}.npz") as z:
            Z, names = np.asarray(z["Z"], np.float64), list(z["names"].astype(str))
        zs = []
        for k in range(2, REPS + 1):                           # runs against each other
            with np.load(a.work / f"r{k}" / cfg / f"Z_{step}.npz") as z:
                zs.append(float(np.max(np.abs(np.asarray(z["Z"], np.float64) - Z))))
        p = med(t, "proiezione_1e4_s")
        syn = res["sintetiche"]["dgcnn_compact" if step == "dgcnn" else "dn_compact"]
        res["config"][cfg] = {
            "checkpoint": ms[0][0]["checkpoint"], "c": ms[0][0]["c"], "n_mesh": ms[0][0]["n_mesh"],
            **{f"{q}_mediana": med(t, q) for q in ("a_muro_s", "avvio_s", "fixed_s", "tasso_per_mesh_s",
                                                    "resto_per_mesh_s", "media_semplice_per_mesh_s",
                                                    "mediana_per_mesh_dopo_n0_s", "fasi_gpu_1e4_s", "fasi_cpu_1e4_s")},
            "proiezione_1e4_s_mediana": p, "ibrido_1e4_s": p + verify,
            "fattore_icp": icp / p, "fattore_icp_ibrido": icp / (p + verify),
            "proiezione_media_semplice_1e4_s_mediana": float(np.median(
                [r["avvio_s"] + N_PROJ * r["media_semplice_per_mesh_s"] + coppie[step] for r in t])),
            "sensibilita_N0": {n0: float(np.median([rule(j, pm, step, coppie[step], n0)["proiezione_1e4_s"]
                                                     for j, pm in ms[1:]])) for n0 in N0_SENS},
            "tasso_famos_su_sintetiche": med(t, "tasso_per_mesh_s") / syn["tasso_per_mesh_s"],
            "prime_20_mesh_ms_mediana": np.median([r["prime_20_mesh_ms"] for r in t], axis=0).tolist(),
            "ripetizioni": reps, "controllo_latenti": z_check(Z, names, Z_REF[cfg]),
            "latenti_fra_ripetizioni_max_abs": zs, "Z_non_finiti": [j["Z_non_finiti"] for j, _ in ms],
            "bk32_max_res_rel": [j.get("bk32_max_res_rel") for j, _ in ms],
            "controllo_coppie": ms[1][0]["controllo_coppie"]}
    res["verifica_icp_s"], res["icp_tutte_le_coppie_s"] = verify, icp
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (a.out / "rows.tex").write_text(rows(res, cr, fe))
    print(json.dumps({"sintetiche": {k: {q: v[q] for q in ("a_muro_s", "proiezione_1e4_s", "fixed_s", "tasso_per_mesh_s",
                                                           "identita_rel", "scarto_dal_paper_rel")}
                                     for k, v in res["sintetiche"].items()},
                      **{k: {q: v[q] for q in ("fixed_s_mediana", "tasso_per_mesh_s_mediana", "proiezione_1e4_s_mediana",
                                               "proiezione_media_semplice_1e4_s_mediana", "ibrido_1e4_s", "fattore_icp",
                                               "fattore_icp_ibrido", "sensibilita_N0", "controllo_latenti")}
                         for k, v in res["config"].items()}}, indent=1), flush=True)


def tw(s: float) -> str:
    return "%.1f\\,s" % s if s < 60 else rv_wall(s)


def rv_wall(s: float) -> str:  # as rv_ext.wall (format of the times of Tab. 4 and supp:tab:retrieve_ext)
    if s < 3600:
        return "%.1f\\,min" % (s / 60)
    return "%.1f\\,h" % (s / 3600) if s < 86400 * 2 else "%.1f\\,d" % (s / 86400)


def rows(res: dict, cr, fe: dict) -> str:
    import csv
    met = {}
    with open(EV / "posthoc/retrieve_ext/metrics.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            met[(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"])] = r
    v = lambda d, sl, ro, m: float(met[(d, sl, ro, m)]["valore"])  # noqa: E731
    icp, verify, C = res["icp_tutte_le_coppie_s"], res["verifica_icp_s"], res["config"]
    syn_open = fe["dn"]["wall_s"]                              # 41.6 min of the table (FORMA-Compact, same network)
    tab = (("FORMA-Open", "open", C["dn_open"]["proiezione_1e4_s_mediana"], syn_open),
           ("FORMA-DGCNN", "dgcnn_s1234", C["dgcnn_compact"]["proiezione_1e4_s_mediana"], fe["dgcnn"]["wall_s"]))
    L = ["% Rows written by forma_famos.py report (this folder) from the job measurements; do not edit by hand.",
         "% POST HOC, descriptive. Time 'FaMoS / synthetic': FaMoS = PROJECTION to 10,000 meshes from the 150 evaluated",
         f"% FaMoS patches as fixed cost per process + steady-state rate (mean per mesh after the first {N0} meshes), median",
         "% of 3 runs after a warm-up, same node type and allocation; synthetic = MEASURED end to end on 10,000 synthetic",
         "% meshes (the same rule returns it unchanged). + ICP adds the rigid-ICP verification time of App. cost;",
         "% ICP/row = full rigid ICP / row time.",
         "%", "% ---- Tab. 4 (tab:retrieve), rows to replace (FORMA-DGCNN = Compact s1234, as in the table):"]
    for lab, sl, f, s in tab:
        for hyb in (False, True):
            ro, add = ("ibrido", verify) if hyb else ("solo", 0.0)
            L.append("%s & %.3f & %.3f & %s / %s & %d / %d$\\times$ \\\\" % (
                "\\quad + ICP, $k{=}10$" if hyb else "\\ours{%s}" % lab, v("famos", sl, ro, "rank1"),
                v("ava", sl, ro, "rank1"), tw(f + add), tw(s + add), round(icp / (f + add)), round(icp / (s + add))))
    L += ["%", "% ---- supp:tab:retrieve_ext, same rows with intervals:"]
    for lab, sl, f, s in tab:
        for hyb in (False, True):
            ro, add = ("ibrido", verify) if hyb else ("solo", 0.0)
            frac = ("%.1f\\%% / %.1f\\%%" % (100 * v("famos", sl, ro, "fraction_coppie"),
                                            100 * v("ava", sl, ro, "fraction_coppie"))) if hyb else "--"
            L.append("%s & %s & %s & %s & %s & %s / %s & %d / %d$\\times$ \\\\" % (
                "\\quad + rigid ICP, $k{=}10$" if hyb else lab, cr.ci(met[("famos", sl, ro, "rank1")]),
                cr.ci(met[("ava", sl, ro, "rank1")]), frac, cr.ci(met[("famos", sl, ro, "mAP")]), tw(f + add),
                tw(s + add), round(icp / (f + add)), round(icp / (s + add))))
    L += ["%", "% ---- supp:tab:cost, section \"measured resources\" (N = 10,000): FaMoS rows, PROJECTED as above.",
          "% CPU (core-h) = CPU-only phases -- 1 core x wall clock (cuDSS host threads not counted, as for FORMA-DN",
          "% measured); GPU (h) = phases with the GPU; x FORMA = against FORMA-DN measured."]
    for lab, cfg in (("FORMA-Open", "dn_open"), ("FORMA-DGCNN-Open", "dgcnn_open"), ("FORMA-DGCNN", "dgcnn_compact")):
        c = C[cfg]
        p = c["proiezione_1e4_s_mediana"]
        L.append("10{,}000 & %s, FaMoS scans (projected) & %.4f--%.4f & %.4f & %s & %.2f \\\\" % (
            lab, c["fasi_cpu_1e4_s_mediana"] / 3600, p / 3600, c["fasi_gpu_1e4_s_mediana"] / 3600, cr.wall(p),
            p / syn_open))
    return "\n".join(L) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("check", "stage", "run", "report"))
    p.add_argument("--config", choices=tuple(CONFIGS))
    p.add_argument("--set", choices=("famos", "synth"), default="famos")
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    {"check": check, "stage": stage, "run": run, "report": report}[a.step](a)


if __name__ == "__main__":
    main()

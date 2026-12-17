#!/usr/bin/env python3
"""supp:tab:human_agreement (POST HOC, descriptive): row of FORMA-DGCNN (Compact recipe, seeds 1234 / 2345 / 3456,
``epoch072_ema``, calibrated c of the seed from ``backbone_ablation/compact/calib``) with d_F and d_P, on the same 100 GNM meshes
of the study and with the same code as ``posthoc/human_agreement/ha.py`` (imported, not modified; not included in this archive).

    CUDA_VISIBLE_DEVICES= experiments/run.sh -u .../hadg.py embed --seed 1234          (one seed per process; CPU, native)
    CUDA_VISIBLE_DEVICES= experiments/run.sh -u .../hadg.py embed --seed 1234 --open   (check: redoes DGCNN-Open s1234)
    v3_work/unified_gt/run.sh -u .../hadg.py agree                              (READS THE RESPONSES)
    (hadg.sbatch: the steps with their runners)

``embed``: the chain of ``ha.step_embed_dgcnn`` (= ``point_variants/dgcnn/ava_embed.py``: ``eval_v3`` on ``zs_embed``,
``--device cpu``, operators and scale table of the spec of ``ha``) with the checkpoint and the sha256 of the ``calib.json`` of the
seed; with ``--open`` it redoes DGCNN-Open s1234 in a check folder, to be compared with the embeddings of the table.
``agree``: gate ``ha.step_repro``; then all the method rows of ``ha.load_methods`` redone against
``human_agreement/results.json`` and, for the FORMA rows, against the cells of the paper at 3 decimals (it stops at any difference);
then the check of the redone DGCNN-Open; finally FORMA-DGCNN: per seed, and the reading over the three seeds (every response is worth the
mean over the seeds of the 0/1 agreement, ties 0.5), with ``ha.by_stratum`` (same crossed SE, Satterthwaite, seed 1234).
Outputs here: ``rows.tex``, ``results.json`` (aggregates only), ``design notes (not included)``; embeddings in ``ha.W/embed_dgcnn``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path.insert(0, str(REPO / "experiments/runs/evidence/posthoc/human_agreement"))
import ha  # noqa: E402

CALIB = REPO / "experiments/runs/evidence/backbone_ablation/compact/calib"
SEEDS = (1234, 2345, 3456)
EMB = ha.W / "embed_dgcnn"
PAPER = REPO / "paper/main_paper_20261118.tex"
COLS = (*ha.STRATA, "overall")
LABEL = r"\ours{FORMA-DGCNN}"


def model(seed: int, open_: bool) -> tuple[dict, Path]:
    """(calib.json, embeddings.npz): Compact from backbone_ablation/compact/calib, Open (check only) from ha.DG_OPEN_CAL."""
    if open_:
        return json.loads(ha.DG_OPEN_CAL.read_text()), EMB / "check_dgcnnopen_s1234" / "embeddings.npz"
    col = f"factorizeddgcnnpurenative_s{seed}"
    return json.loads((CALIB / col / "calib.json").read_text()), EMB / col / "embeddings.npz"


def step_embed(a) -> None:
    """``ha.step_embed_dgcnn`` with the checkpoint of the seed (and the checks of ``ava_embed``: expected meshes and checkpoint)."""
    import torch
    torch.set_num_threads(int(os.environ.get("DG_THREADS", "1")))
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    sys.path.insert(0, str(REPO / "experiments/ava256"))
    import conf_common as cc
    import conf_embed as ce
    s = cc.load(ha.SPEC)
    st = s["embed"]["sets"]["eval_view"]
    cal, out = model(a.seed, a.open)
    ck = Path(cal["checkpoint"])
    if cc.sha256(ck) != cal["sha256_checkpoint"]:
        raise SystemExit(f"sha256 of the checkpoint of seed {a.seed} different")
    if out.exists():
        raise SystemExit(f"{out}: already present, not overwritten")
    root = ce.ops_root(s, "eval_view")
    items = ce.items_of(s, "eval_view")
    have = sorted(q.name for q in (root / "ops").glob("*.npz") if not q.name.startswith("."))
    if have != sorted(q.name for _, _, q in items):
        raise SystemExit(f"operators {len(have)} against {len(items)} meshes")
    table = cc.rp(st["scale_table"])
    sys.path.insert(0, str(ce.TRAINER))
    dom, rsrc = ce.domain_rotation(s, table)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(ce.ENV, FORMA_V3_SCALE_TABLES=str(table))
    import eval_v3
    t0 = time.time()
    sys.argv = [eval_v3.__file__, "--", str(ce.ZS_EMBED), "--model_path", str(ck), "--data_dir", str(root / "ops"),
                "--dist_npz", str(root / "names.npz"), *ce.ARGS, "--device", "cpu", "--embeddings_out", str(out)]
    with torch.no_grad():
        eval_v3.main()
    with np.load(out, allow_pickle=True) as z:
        Z = np.asarray(z["Z"])
        subj, ckz = sorted(str(x) for x in z["subjects"]), str(z["checkpoint"])
    if subj != [ha.sid(k) for k in range(ha.N)] or Path(ckz).resolve() != ck.resolve():
        raise SystemExit(f"{out}: meshes or checkpoint different from the expected ones")
    ha.wjson(out.parent / "embed.json", {"checkpoint": str(ck), "checkpoint_sha256": cal["sha256_checkpoint"],
                                         "c_median": cal["c_median"], "meshes": int(len(Z)),
                                         "nonfinite": int((~np.isfinite(Z).all(1)).sum()), "domain": dom,
                                         "rotation_source": rsrc, "args": list(ce.ARGS) + ["--device", "cpu"],
                                         "torch_threads": torch.get_num_threads(), "seconds": time.time() - t0,
                                         "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID")})
    print(f"[hadg-embed] seed {a.seed}{' (open)' if a.open else ''}: Z {Z.shape} in {time.time() - t0:.0f}s -> {out}",
          flush=True)


def forma_D(path: Path, ck: str, c: float) -> dict:
    """{'dF': D, 'dP': D} (N, N) in the indices gnmNNNN, as the ``forma`` of ``ha.load_methods`` (c, c)."""
    sys.path.insert(0, str(REPO / "v3_work/trainer/tools"))
    import fact_paired as fp
    with np.load(path, allow_pickle=True) as z:
        Z, subj = np.asarray(z["Z"], np.float64), [str(x) for x in z["subjects"]]
    if sorted(subj) != [ha.sid(k) for k in range(ha.N)] or not np.isfinite(Z).all():
        raise SystemExit(f"{path}: missing meshes or non-finite embeddings")
    pos = [int(x[2:]) - ha.ID0 for x in subj]
    i, j = np.triu_indices(len(Z), 1)
    d = fp.distances(Z, i, j, Path(ck), (c, c))
    out = {}
    for rd, k in (("form_cal", "dF"), ("shape", "dP")):
        P = np.zeros((len(Z), len(Z)))
        P[i, j] = P[j, i] = d[rd]
        A = np.full((ha.N, ha.N), np.nan)
        A[np.ix_(pos, pos)] = P
        out[k] = A
    return out


def paper_rows() -> dict:
    """{label: [4 cells \\ci]} of the rows of supp:tab:human_agreement in the paper (read only)."""
    src = PAPER.read_text()
    k = src.index(r"\label{supp:tab:human_agreement}")
    body = src[k:src.index(r"\end{tabular*}", k)]
    rows = {}
    for line in body.splitlines():
        cells = re.findall(r"\\ci\{[^}]*\}\{[^}]*\}\{[^}]*\}", line)
        if len(cells) == 4:
            rows[line.split("&")[0].strip()] = cells
    return rows


def step_agree(a) -> None:
    rp = ha.step_repro(a)                                             # gate: it stops at any difference
    av, v, meta, trip, _ = ha.votes()
    seen_t = v.seen.any(0)
    old = json.loads((ha.HERE / "results.json").read_text())
    Mth, prov = ha.load_methods(trip, v.tids)
    pap = paper_rows()
    bad, chk = [], {"methods_vs_results_json": {}, "forma_vs_paper": {}}
    # 1) the existing rows: all against results.json (point and CI), the FORMA rows against the paper at 3 decimals
    for key, (lab, grp, D) in Mth.items():
        r = ha.by_stratum(av, v, ha.hits(v, ha.choices(D, trip, v.tids)))
        dmax = max(abs(r[c][x] - old["methods"][key][c][x]) for c in COLS for x in ("q", "ci_low", "ci_high"))
        chk["methods_vs_results_json"][key] = dmax
        if dmax > 1e-12:
            bad.append(f"{key}: difference {dmax:.2e} against results.json")
        if grp == "FORMA":
            got, want = [ha.cell(r[c]) for c in COLS], pap.get(ha.TEX_LABEL[key])
            chk["forma_vs_paper"][key] = {"paper": want, "recomputed": got, "ok": got == want}
            if got != want:
                bad.append(f"{key}: cells {got} against the paper {want}")
    # 2) the embedding chain redone on DGCNN-Open s1234: embeddings and choices equal to those of the table
    cal_o, p_o = model(1234, True)
    with np.load(p_o, allow_pickle=True) as z1, np.load(ha.W / "embed_dgcnn/dgcnnopen_s1234/embeddings.npz",
                                                        allow_pickle=True) as z0:
        o1 = np.argsort([str(x) for x in z1["subjects"]])
        o0 = np.argsort([str(x) for x in z0["subjects"]])
        dz = float(np.abs(np.asarray(z1["Z"], np.float64)[o1] - np.asarray(z0["Z"], np.float64)[o0]).max())
    Do = forma_D(p_o, cal_o["checkpoint"], float(cal_o["c_median"]))
    same = {k: int((ha.choices(Do[k], trip, v.tids) != ha.choices(Mth[f"dgcnn_open_s1234|{k}"][2], trip, v.tids))[seen_t]
                   .sum()) for k in ("dF", "dP")}
    chk["open_rerun"] = {"Z_max_abs": dz, "tol_Z": 5e-3, "choice_mismatches_seen": same}
    if dz > 5e-3 or any(same.values()):
        bad.append(f"DGCNN-Open redone: Z {dz:.2e}, different choices {same}")
    print(f"[hadg] checks: existing rows max {max(chk['methods_vs_results_json'].values()):.2e}; FORMA against the "
          f"paper {sum(x['ok'] for x in chk['forma_vs_paper'].values())}/{len(chk['forma_vs_paper'])}; DGCNN-Open "
          f"redone Z {dz:.2e}, different choices {same}", flush=True)
    if bad:
        HERE.joinpath("controls_failed.json").write_text(json.dumps({"failures": bad, **chk}, indent=1))
        raise SystemExit(f"[hadg] REPRODUCTION FAILED: {bad}")
    # 3) FORMA-DGCNN: per seed and reading over the three seeds (mean per response of the 0/1 agreement, ties 0.5)
    res = {"label": "POST HOC, descriptive", "reproduction": {"repro_ok": rp["ok"], **chk}, "seeds": {}, "mean": {},
           "rules": {"mean_over_seeds": "per response: mean over seeds of hits (1 agree, 0 disagree, tie/failure 0.5)",
                     **old["rules"]}, "n": old["n"]}
    Hs, chs = {"dF": [], "dP": []}, {"dF": [], "dP": []}
    for s in SEEDS:
        cal, p = model(s, False)
        e = json.loads((p.parent / "embed.json").read_text())
        if e["checkpoint_sha256"] != cal["sha256_checkpoint"] or e["nonfinite"]:
            raise SystemExit(f"seed {s}: invalid embeddings ({p.parent / 'embed.json'})")
        D = forma_D(p, cal["checkpoint"], float(cal["c_median"]))
        res["seeds"][f"s{s}"] = {"c": float(cal["c_median"]), "checkpoint": cal["checkpoint"],
                           "calibration": ha.rel(CALIB / f"factorizeddgcnnpurenative_s{s}" / "calib.json"),
                           "embeddings": ha.rel(p)}
        for k in ("dF", "dP"):
            ch = ha.choices(D[k], trip, v.tids)
            H = ha.hits(v, ch)
            r = ha.by_stratum(av, v, H)
            r.update(ties_seen=int(((ch == 0) & seen_t).sum()), failures_seen=int((np.isnan(ch) & seen_t).sum()))
            res["seeds"][f"s{s}"][k] = r
            Hs[k].append(H)
            chs[k].append(ch)
            print(f"[hadg] DGCNN s{s} {k}: " + ", ".join(f"{c} {r[c]['q']:.3f} [{r[c]['ci_low']:.3f}, "
                                                        f"{r[c]['ci_high']:.3f}]" for c in COLS) +
                  f"; ties {r['ties_seen']}, failures {r['failures_seen']}", flush=True)
    for k in ("dF", "dP"):
        r = ha.by_stratum(av, v, np.mean(Hs[k], axis=0))
        C = np.stack(chs[k])
        r["seeds_same_choice_seen"] = float((C == C[0]).all(0)[seen_t].mean())
        res["mean"][k] = r
        print(f"[hadg] DGCNN mean of the seeds {k}: " + ", ".join(f"{c} {r[c]['q']:.3f} [{r[c]['ci_low']:.3f}, "
                                                            f"{r[c]['ci_high']:.3f}]" for c in COLS) +
              f"; same choice in the 3 seeds {r['seeds_same_choice_seen']:.3f}", flush=True)
    ha.wjson(HERE / "results.json", res)
    write_out(res)


def write_out(res: dict) -> None:
    lab = {"dF": "$d_F$", "dP": "$d_P$"}
    L = ["% POST HOC, descriptive. FORMA-DGCNN: Compact recipe, DGCNN encoder; per response, mean over seeds 1-3 of the",
         "% 0/1 agreement (ties 0.5); same crossed SE and fixed seed as the other method rows."]
    L += [f"  {LABEL}, {lab[k]} & " + " & ".join(ha.cell(res["mean"][k][c]) for c in COLS) + r" \\" for k in ("dF", "dP")]
    (HERE / "rows.tex").write_text("\n".join(L) + "\n")
    st = {"F_vs_S": "form vs shape", "F_vs_size": "form vs size alone", "S_vs_maxabs": "shape vs max. coordinate",
          "overall": "overall"}
    P = ["# PROVENANCE: supp:tab:human_agreement, rows FORMA-DGCNN (POST HOC, descriptive)", "",
         "Script: `experiments/runs/evidence/posthoc/supp_fill/S52_human_agreement/hadg.py` (embed, agree), runner `hadg.sbatch`; "
         "functions of `posthoc/human_agreement/ha.py` (choices, hits, by_stratum = analyze_v2.crossed_se, 2000 replicates, "
         "seed 1234, Satterthwaite t). Meshes: the 100 GNM identities of the study (`ha.py stage`). Responses: anonymous CSV "
         "of study v2 read with analyze_v2 (aggregates only). n = responses / triplets seen in the stratum.", "",
         "| row | stratum | value [95% CI] | n | reading | input |", "|---|---|---|---|---|---|"]
    inp = "; ".join(f"s{s}: c {res['seeds'][f's{s}']['c']:.4f}, `{res['seeds'][f's{s}']['embeddings']}`, "
                    f"`{res['seeds'][f's{s}']['calibration']}`" for s in SEEDS)
    for k in ("dF", "dP"):
        for c in COLS:
            r = res["mean"][k][c]
            P.append(f"| FORMA-DGCNN {lab[k]} | {st[c]} | {r['q']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
                     f"{r['n_responses']} / {r['n_triplets']} | mean of the 3 seeds per response | {inp} |")
    P += ["", "## Separate seeds (not in the paper)", "", "| seed | reading | " + " | ".join(st[c] for c in COLS) +
          " | ties / failures |", "|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for k in ("dF", "dP"):
            r = res["seeds"][f"s{s}"][k]
            P.append(f"| s{s} | {lab[k]} | " + " | ".join(f"{r[c]['q']:.3f} [{r[c]['ci_low']:.3f}, {r[c]['ci_high']:.3f}]"
                                                         for c in COLS) +
                     f" | {r['ties_seen']} / {r['failures_seen']} |")
    P += ["", "Identical choice in the 3 seeds (seen triplets): " +
          ", ".join(f"{lab[k]} {res['mean'][k]['seeds_same_choice_seen']:.3f}" for k in ("dF", "dP")) + "."]
    ck = res["reproduction"]
    P += ["", "## Checks (before the new numbers)", "",
          f"- `ha.step_repro` (published numbers of the study): ok = {ck['repro_ok']}.",
          f"- All the {len(ck['methods_vs_results_json'])} method rows redone against `human_agreement/results.json`: "
          f"maximum difference {max(ck['methods_vs_results_json'].values()):.1e}.",
          f"- FORMA rows against the paper at 3 decimals: {sum(x['ok'] for x in ck['forma_vs_paper'].values())}/"
          f"{len(ck['forma_vs_paper'])} equal (FORMA-Open d_F and d_P included).",
          f"- Embedding chain redone on DGCNN-Open s1234: Z max |diff| {ck['open_rerun']['Z_max_abs']:.1e} "
          f"(tolerance {ck['open_rerun']['tol_Z']}), different choices on the seen triplets "
          f"{ck['open_rerun']['choice_mismatches_seen']}."]
    (HERE / "design notes (not included)").write_text("\n".join(P) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "agree", "tex"))
    p.add_argument("--seed", type=int, choices=SEEDS, default=1234)
    p.add_argument("--open", action="store_true", help="embed: redoes DGCNN-Open s1234 (check of the chain)")
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only inside Slurm (srun or sbatch)")
    if a.step == "tex":
        write_out(json.loads((HERE / "results.json").read_text()))
        return
    {"embed": step_embed, "agree": step_agree}[a.step](a)


if __name__ == "__main__":
    main()

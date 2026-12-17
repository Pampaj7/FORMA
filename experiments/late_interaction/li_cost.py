#!/usr/bin/env python3
"""Per-comparison cost of the late interaction, on the same node as the vector comparison and the ICP.

    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 EXPERIMENTS_NV=--nv experiments/competitors/gw_percettivi/gp_run.sh \
        experiments/late_interaction/li_cost.py --work <tmp>                               (li.sbatch, step cost; L40S)

Sample = that of ``experiments/cost_comparison/cc.py sample`` (HIFI3D, pairs original-down8k, original-up60k,
down8k-up60k, ``N_PAIRS`` per type, and the timed meshes), written by ``li.sbatch`` in ``OUT/cost/cc``; in the same
job ``cc.py geo --metric icp`` (per-pair ICP + Chamfer in mm, single-thread CPU) and ``cc.py cmp`` (d_F and d_P between
vectors, ``fact_paired.distances``, in blocks of all the pairs of N meshes, single-thread CPU), with their definitions.

Here, seed s1234, GPU: per mesh the forward with the tokens (``li_tokens.Embedder``: the same forward as the vector, plus the
reading of the per-vertex features) and the FPS subsample with the Voronoi masses; per ISOLATED pair (one at a time,
``torch.cuda.synchronize``) every variant (``li_dist.chamfer_pair``; ``cost_batch`` + ``chamfer_batch`` /
``sinkhorn_batch`` with a block of one pair), epsilon of the seed from ``WORK/dist/s1234/run.json``. One
warm-up round excluded + ``--reps`` rounds; per element the median of the rounds, then median [p25, p75] across the elements
(like ``cc.report``). Memory per mesh: bytes of the tokens (float32) versus the [s, u] vector. The operators of the mesh
(identical for vector and tokens) are not recomputed: they are in ``cost_comparison`` (``cc.py ops``). Outputs
``OUT/cost/cost.json`` (table for ``results.md``) and ``OUT/cost/tempi.csv``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import li_common as lc

CC_OUT = lc.OUT / "cost" / "cc"


def fmt(s: float) -> str:
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.2f} ms"
    return f"{s * 1e6:.2f} us"


def stats(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"n": len(x), "median": float(np.median(x)), "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    import li_dist as ld
    import li_tokens as lt
    S = json.loads((CC_OUT / "parts" / "sample.json").read_text())
    sets = lc.load_sets()
    st = sets["hifi3d"]
    E = lt.Embedder("s1234", [st["table"]])
    torch = E.torch
    eps = json.loads((lc.WORK / "dist" / "s1234" / "run.json").read_text())["eps"]
    ch = json.loads((lc.OUT / "pilot_choice.json").read_text())["choice"]
    ds = E.base.GTReadyDataset(st["ops"])
    pos = {Path(f).name: k for k, f in enumerate(ds.files)}
    meshes = sorted({int(x) for pr in S["pairs"] for x in pr[:2]})
    name = {k: Path(S["path"][str(k)]).name for k in meshes}
    timed = set(int(k) for k in S["timed"])
    rows, tok = [], {}
    for r in range(a.reps + 1):                                          # per mesh: forward with the tokens, subsample
        for k in (meshes if r == 0 else sorted(timed)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z, Z, w, X = E(ds, pos[name[k]])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            idx, m = lt.subsample(X, w, lc.N_SUB)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            rows += [{"level": "mesh", "item": name[k], "rep": r, "phase": ph, "s": s}
                     for ph, s in (("forward_e_token", t1 - t0), ("sottocampione", t2 - t1))]
            if r == 0:
                tok[k] = (Z, w, Z[idx], m, Z.numel() * 4, z.size * 4)
    mu = torch.cat([tok[k][0] for k in meshes]).mean(0, keepdim=True)  # centring like li_tokens.embed_set
    tok = {k: (Z - mu, w, Sx - mu, m, nb, nz) for k, (Z, w, Sx, m, nb, nz) in tok.items()}
    for r in range(a.reps + 1):                                          # per isolated pair
        for pa, pb, typ in S["pairs"]:
            A, B = tok[int(pa)], tok[int(pb)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ld.chamfer_pair(A[0], A[1], B[0], B[1])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            C = ld.cost_batch(A[2][None], B[2][None])
            ld.chamfer_batch(C, A[3][None], B[3][None]).cpu()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            C = ld.cost_batch(A[2][None], B[2][None])
            ld.sinkhorn_batch(C, A[3][None], B[3][None], eps)[0].cpu()
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            rows += [{"level": "coppia", "item": f"{pa}|{pb}", "group": typ, "rep": r, "phase": v, "s": s}
                     for v, s in zip(lc.VARIANTS, (t1 - t0, t2 - t1, t3 - t2))]
    import pandas as pd
    df = pd.DataFrame(rows)
    (lc.OUT / "cost").mkdir(parents=True, exist_ok=True)
    df.to_csv(lc.OUT / "cost" / "tempi.csv", index=False)
    it = df[df["rep"] > 0].groupby(["level", "item", "phase"], as_index=False)["s"].median()
    out = {"variant_prereg_declared": ch, "eps": eps, "n_sub": lc.N_SUB, "gpu": torch.cuda.get_device_name(0),
           "per_coppia": {v: stats(it[(it.level == "coppia") & (it.phase == v)]["s"]) for v in lc.VARIANTS},
           "per_mesh": {ph: stats(it[(it.level == "mesh") & (it.phase == ph)]["s"])
                        for ph in ("forward_e_token", "sottocampione")},
           "byte_per_mesh": {"token": stats([t[4] for t in tok.values()]), "vector": stats([t[5] for t in tok.values()]),
                             "sottocampione": lc.N_SUB * 256 * 4}, **lc.stamp()}
    cc = {}                                                              # ICP and vectors from the parts of cc.py, same job
    icp = pd.DataFrame(json.loads((CC_OUT / "parts" / "icp.json").read_text())["rows"])
    icp = icp[(icp.level == "coppia") & (icp.rep > 0)].groupby(["item", "phase"], as_index=False)["s"].median()
    cc["icp_per_coppia"] = stats(icp.groupby("item")["s"].sum())
    cm = json.loads((CC_OUT / "parts" / "cmp.json").read_text())
    cmd = pd.DataFrame(cm["rows"])
    for N in cm["n_cmp"]:
        b = cmd[(cmd.group == f"N={N}") & (cmd.rep > 0) & (cmd.phase == "confronti")]["s"]
        cc[f"vector_per_coppia_N{N}"] = float(np.median(b)) / (N * (N - 1) / 2)
    c1 = cmd[(cmd.phase == "chiamata_1_coppia") & (cmd.rep > 0)]["s"]
    cc["vector_chiamata_1_coppia"] = float(np.median(c1))
    cc["env_icp"] = json.loads((CC_OUT / "parts" / "icp.json").read_text())["env"]
    out["cc"] = cc
    pc = out["per_coppia"]
    md = [f"Node `{out['host']}`, job {out['job']}, GPU {out['gpu']}; CPU {cc['env_icp'].get('cpu', '-')} single thread "
          "for the ICP and the vectors. Sample of `cc.py sample` (HIFI3D, 3 types of pairs, "
          f"{int(pc[ch]['n'])} pairs); median [p25, p75] across the pairs of the median of {a.reps} rounds.", "",
          "| method | device | per pair |", "|---|---|---|"]
    for v in lc.VARIANTS:
        md.append(f"| late interaction, {v}{' **(declared)**' if v == ch else ''} | GPU, isolated pair | "
                  f"{fmt(pc[v]['median'])} [{fmt(pc[v]['p25'])}, {fmt(pc[v]['p75'])}] |")
    md += [f"| vectors [s, u] (d_F and d_P), in blocks of all the pairs of N meshes | CPU 1 thread | " +
           ", ".join(f"N = {N}: {fmt(cc[f'vector_per_coppia_N{N}'])}" for N in cm["n_cmp"]) + " |",
           f"| vectors, one call of `fact_paired.distances` for one pair (rereads the checkpoint) | CPU 1 thread | "
           f"{fmt(cc['vector_chiamata_1_coppia'])} |",
           f"| ICP + Chamfer in mm | CPU 1 thread | {fmt(cc['icp_per_coppia']['median'])} "
           f"[{fmt(cc['icp_per_coppia']['p25'])}, {fmt(cc['icp_per_coppia']['p75'])}] |", "",
           f"Per mesh (once, GPU): forward with the tokens {fmt(out['per_mesh']['forward_e_token']['median'])}, "
           f"FPS subsample + Voronoi {fmt(out['per_mesh']['sottocampione']['median'])}. Memory per mesh: tokens "
           f"{out['byte_per_mesh']['token']['median'] / 2 ** 20:.1f} MiB (median, float32) versus "
           f"{out['byte_per_mesh']['vector']['median']:.0f} bytes of the vector; subsample "
           f"{out['byte_per_mesh']['sottocampione'] / 2 ** 20:.2f} MiB."]
    out["md"] = md
    lc.atomic_json(lc.OUT / "cost" / "cost.json", out)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()

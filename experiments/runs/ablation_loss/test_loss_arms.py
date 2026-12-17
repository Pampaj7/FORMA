#!/usr/bin/env python
"""CPU test of the arms of the loss ablation (PLAN.md), on SYNTHETIC data (grid surfaces generated here, diffusion-net
operators computed here, synthetic GT): no dataset, no checkpoint.

  1. run dir: with the new flag (--lambda-stress, out of the hash at its default) the pilot runs find their run dir again
     (node0/launch.txt -> train_v3.make_run_dir == directory on disk);
  2. arms: launch line = that of pilot S plus the flags of ``launch.sh args <arm>``, parse + check_args of the
     stream trainer; the expected fields per arm; A6 has the same arguments as the ctrlfr arm of massive_node.sh;
  3. terms: STEPS Adam steps (grouped forward of the trainer, StepEmbedder, on the synthetic batch 5 identities x 2
     discretizations) per arm; at every step loss = sum of the terms with the EXPECTED weights (table WEIGHTS, written here
     and not read from the code), finite, and the removed-but-computed terms (stress in A2, mesh in A4) nonzero;
     A5: no scale drawn (draw_log_scales None);
  4. A6: a single embedding (EncoderV3, 256 per mesh, no size head), no size term, batch GT = FR vectors
     (args.stream_gt, the choice of consumer.py): the subject stress is stress_loss against the FR GT, not SR;
  5. non-regression: with the default flags, loss, terms, Z, gradients and weights after STEPS steps IDENTICAL (torch.equal)
     to those of the ``--ref`` code (copy at the commit before the flags, test_loss_arms.sh), in a subprocess; likewise with
     explicit ``--lambda-stress 1``.

    srun -p <partition> --gres=NONE --exclude=<host> -c 4 --mem=16G --time=00:30:00 \
        experiments/runs/ablation_loss/test_loss_arms.sh <reference commit>
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BB = REPO / "experiments/runs/backbone_ablation"
BASE_LAUNCH = BB / "S/node0/launch.txt"                 # pilot S, seed 1234 (A0 = this recipe)
PILOT_RUNS = ("S", "S_s2345", "S_s3456", "S_identity", "S_nograd", "S_logt", "dgcnn")
C3F = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f"
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6")
STEPS = 3
N_SUBJ, TOPOS, K_EIG = 5, ((15, "original"), (18, "remesh")), 128
# expected weights of the terms in the loss, per arm (PLAN.md; recipe: 1, 0.5, 1, 0.5, 0.25, 1)
W0 = {"subject_stress": 1.0, "subject_rank": 0.5, "mesh_stress": 1.0, "mesh_rank": 0.5, "id": 0.25, "size_mse": 1.0}
WEIGHTS = {"A0": W0, "A1": {**W0, "subject_rank": 0.0, "mesh_rank": 0.0},
           "A2": {**W0, "subject_stress": 0.0, "mesh_stress": 0.0}, "A3": {**W0, "id": 0.0},
           "A4": {**W0, "mesh_stress": 0.0, "mesh_rank": 0.0}, "A5": W0, "A6": {**W0, "size_mse": 0.0}}
# removed terms that the code computes anyway (must be != 0 so that the weight check is not trivial)
COMPUTED_OFF = {"A2": ("subject_stress", "mesh_stress"), "A4": ("mesh_stress", "mesh_rank")}


def use_code(code: Path) -> None:
    for p in (code / "v3_work/stream", code / "v3_work/trainer"):
        sys.path.insert(0, str(p))


def base_argv() -> list:
    return shlex.split(BASE_LAUNCH.read_text())[1:]


def arm_tokens(arm: str) -> list:
    return shlex.split(subprocess.run(["bash", str(HERE / "launch.sh"), "args", arm], check=True, capture_output=True,
                                      text=True).stdout)


def parse(argv: list):
    import train_stream as ts
    a = ts.build_parser().parse_args(argv)
    ts.tv.check_args(a)
    return a


def grid_faces(n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    v = (i * n + j).ravel()
    return np.concatenate([np.stack([v, v + n, v + 1], 1), np.stack([v + 1, v + n, v + n + 1], 1)])


def synthetic_pack(path: Path) -> None:
    """5 identities (bell surfaces with their own width, height and size) x 2 grids; GT: FR vectors (centred
    points, units as the vectors of targets.py) and SR (FR / centroid size) of 64 points per identity, log S."""
    from diffusion_net.geometry import compute_operators
    rng = np.random.default_rng(20261029)
    subjects = [f"id{100001 + i}" for i in range(N_SUBJ)]        # gnm domain for common.domain_of
    data, entries, fr, sr, log_s = [], [], {}, {}, {}
    for sid in subjects:
        a = rng.uniform(0.6, 1.4, 4)
        for res, topo in TOPOS:
            u, v = np.meshgrid(np.linspace(-1, 1, res), np.linspace(-1, 1, res), indexing="ij")
            z = a[1] * np.exp(-(u ** 2 + v ** 2) / a[2]) + 0.1 * a[3] * u * v
            V = torch.tensor(np.stack([a[0] * u, v, z], -1).reshape(-1, 3), dtype=torch.float32)
            F = torch.tensor(grid_faces(res), dtype=torch.int64)
            _, mass, _L, evals, evecs, gx, gy = compute_operators(V, F, k_eig=K_EIG)
            data.append({"verts": V, "faces": F, "mass": mass.float(), "evals": evals.float(), "evecs": evecs.float(),
                         "gradX": gx.to(torch.float32), "gradY": gy.to(torch.float32)})
            entries.append((sid, len(data) - 1, topo, "none"))
        P = rng.normal(size=(64, 3)) * a[:3] * (40.0 + 30.0 * a[3])
        P = P - P.mean(0)
        S = float(np.sqrt((P ** 2).sum(1).mean()))
        fr[sid], sr[sid], log_s[sid] = P.ravel().astype(np.float32), (P / S).ravel().astype(np.float32), float(np.log(S))
    torch.save({"subjects": subjects, "data": data, "entries": entries, "fr": fr, "sr": sr, "log_s": log_s}, path)


def run_steps(args, pack: dict, steps: int = STEPS) -> dict:
    """The step of train_v3.train_epoch (scales, StepEmbedder, head, loss, clip, Adam) ``steps`` times, rank 0."""
    import factorized_v3 as fz
    import losses_v3 as L3
    import targets
    from consumer import StreamGT
    from model_v3 import StepEmbedder, build_model_v3
    torch.set_num_threads(1)
    if args.head in fz.FACTORIZED:
        args.size_init = float(np.mean(list(pack["log_s"].values())))
    torch.manual_seed(args.seed)
    model = build_model_v3(args, torch.device("cpu"))
    model.train()
    emb = StepEmbedder(model, args.forward, args.bucket_ratio, args.pad_slack)
    emb.fast_data = bool(args.fast_data)
    emb.bind(pack["data"], None)
    gt = StreamGT(1.0, targets.gt_unit(args.stream_gt))
    for sid in pack["subjects"]:      # consumer.py: vec = rd.target(g, gt_kind), gt_kind = --stream-gt
        gt.register(sid, pack[args.stream_gt][sid], "gnm", pack["log_s"][sid])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out = {"loss": [], "terms": [], "Z": [], "log_a": []}
    entries = pack["entries"]
    for n in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        log_a = fz.draw_log_scales(args.scale_aug, len(entries), args.seed, 0, n)
        emb.__dict__["log_scales"] = log_a
        Z = emb(entries, 0.0, bool(args.train_latent_noise))
        batch = L3.StepBatch(Z=Z, mesh_subjects=[e[0] for e in entries], mesh_topos=[e[2] for e in entries],
                             batch_subjects=list(pack["subjects"]), gt=gt, name_to_idx=gt.name_to_idx)
        if args.head in fz.FACTORIZED:
            loss, terms = fz.factorized_loss(args, batch, pack["log_s"], log_a)
        else:
            loss, terms = L3.compute_loss(args.loss, batch, args)
        loss.backward()
        if n == steps:
            out["grads"] = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        out["loss"].append(loss.detach().clone())
        out["terms"].append(dict(terms))
        out["Z"].append(Z.detach().clone())
        out["log_a"].append(log_a)
    out["params"] = {k: p.detach().clone() for k, p in model.named_parameters()}
    out["model"] = model
    return out


def worker(a) -> None:
    """Subprocess of the non-regression test: the code of ``--code`` (no module of the live repo)."""
    use_code(Path(a.worker))
    pack = torch.load(a.pack, weights_only=False)
    r = run_steps(parse(json.loads(a.argv)), pack)
    r.pop("model")
    torch.save(r, a.dump)


def same(x: dict, y: dict) -> dict:
    eq = lambda u, v: bool(torch.equal(u, v))      # noqa: E731
    out = {"loss": all(eq(u, v) for u, v in zip(x["loss"], y["loss"])), "terms": x["terms"] == y["terms"],
           "Z": all(eq(u, v) for u, v in zip(x["Z"], y["Z"])),
           "grads": x["grads"].keys() == y["grads"].keys() and all(eq(x["grads"][k], y["grads"][k]) for k in x["grads"]),
           "params": x["params"].keys() == y["params"].keys() and all(eq(x["params"][k], y["params"][k]) for k in x["params"])}
    out["pass"] = all(out.values())
    out["loss_live"] = [float(v) for v in x["loss"]]
    out["loss_ref"] = [float(v) for v in y["loss"]]
    return out


def t_run_dirs() -> dict:
    import train_v3 as T3
    rows, ok = {}, True
    for run in PILOT_RUNS:
        a = parse(base_argv() if run == "S" else shlex.split((BB / run / "node0/launch.txt").read_text())[1:])
        got = T3.make_run_dir(a).name
        want = sorted(p.name for p in (BB / run / "runs").glob("v3_*"))
        rows[run] = {"got": got, "on_disk": want, "same": want == [got]}
        ok &= want == [got]
    a2 = parse(base_argv() + arm_tokens("A2"))
    rows["A2_differs_from_A0"] = T3.make_run_dir(a2).name != rows["S"]["got"]
    ok &= rows["A2_differs_from_A0"]
    return {"pass": bool(ok), "runs": rows}


def ctrlfr_argv() -> list:
    """The line of S with the block of the ctrlfr arm of massive_node.sh in place of the factorized one."""
    argv, out, i = base_argv(), [], 0
    drop = {"--head", "--size-table", "--scale-aug", "--gt-scale", "--stream-gt", "--dist_npz"}
    while i < len(argv):
        if argv[i] in drop:
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out + ["--stream-gt", "fr", "--dist_npz", str(C3F / "gt_frcal.npz")]


def t_arms(pack: dict) -> dict:
    import factorized_v3 as fz
    from latent_loss import stress_loss
    from model_v3 import EncoderV3
    rows, ok = {}, True
    a0 = parse(base_argv())
    for arm in ARMS:
        tok = arm_tokens(arm)
        a = parse(base_argv() + tok)
        r = {"tokens": tok, "lambda_rank": a.lambda_rank, "lambda_stress": a.lambda_stress, "use_id_loss": a.use_id_loss,
             "lambda_mesh": a.lambda_mesh, "lambda_subject": a.lambda_subject, "scale_aug": a.scale_aug, "head": a.head,
             "stream_gt": a.stream_gt, "dist_npz": Path(a.dist_npz).name, "size_table": a.size_table, "gt_scale": a.gt_scale}
        diff = sorted(k for k in vars(a) if vars(a)[k] != vars(a0).get(k))
        r["args_changed_vs_A0"] = diff
        res = run_steps(a, pack)
        W = WEIGHTS[arm]
        err = []
        for loss, terms in zip(res["loss"], res["terms"]):
            want = sum(w * float(terms.get(k, 0.0)) for k, w in W.items())
            err.append(abs(float(loss) - want) / max(abs(want), 1e-12))
        r["loss"] = [float(v) for v in res["loss"]]
        r["terms_step1"] = res["terms"][0]
        r["max_rel_err_loss_vs_weights"] = max(err)
        r["finite"] = all(bool(torch.isfinite(v)) for v in res["loss"])
        r["off_terms_nonzero"] = {k: res["terms"][0][k] for k in COMPUTED_OFF.get(arm, ())}
        good = r["finite"] and r["max_rel_err_loss_vs_weights"] < 1e-5 and all(v != 0 for v in r["off_terms_nonzero"].values())
        m = res["model"]
        r["Z_dim"] = int(res["Z"][0].shape[1])
        r["n_params"] = sum(p.numel() for p in m.parameters())
        if arm == "A1":
            good &= a.lambda_rank == 0 and res["terms"][0]["subject_rank"] == 0 == res["terms"][0]["mesh_rank"]
        elif arm == "A2":
            good &= a.lambda_stress == 0 and a.lambda_rank == 0.5
        elif arm == "A3":
            good &= not a.use_id_loss and res["terms"][0]["id"] == 0
        elif arm == "A4":
            good &= a.lambda_mesh == 0 and a.lambda_subject == 1
        elif arm == "A5":
            r["log_a"] = "None" if res["log_a"][0] is None else "estratte"
            good &= a.scale_aug == "" and all(x is None for x in res["log_a"]) and a.head == "factorized"
        elif arm == "A6":
            # a single embedding; the loss on the FR GT: subject stress = stress_loss(means, FR GT) and != against the SR
            Z = res["Z"][0].double()
            subj = pack["subjects"]
            ent = pack["entries"]
            means = torch.stack([Z[[i for i, e in enumerate(ent) if e[0] == s]].mean(0) for s in subj])
            def D(kind):      # noqa: E306
                X = np.stack([pack[kind][s] for s in subj]).astype(np.float64)
                return torch.as_tensor(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)))
            s_fr, s_sr = float(stress_loss(means, D("fr"))), float(stress_loss(means, D("sr")))
            r.update(subject_stress_trainer=res["terms"][0]["subject_stress"], stress_vs_fr=s_fr, stress_vs_sr=s_sr,
                     model=type(m).__name__, has_size_head=hasattr(m, "size_head"),
                     same_args_as_ctrlfr=vars(a) == vars(parse(ctrlfr_argv())), all_logs_none=all(x is None for x in res["log_a"]))
            good &= (type(m) is EncoderV3 and not hasattr(m, "size_head") and r["Z_dim"] == 256 and a.stream_gt == "fr"
                     and "size_mse" not in res["terms"][0] and abs(s_fr - r["subject_stress_trainer"]) < 1e-5 * s_fr
                     and abs(s_sr - s_fr) > 1e-3 * s_fr and r["same_args_as_ctrlfr"] and r["all_logs_none"])
        else:
            good &= r["Z_dim"] == 257 and a.scale_aug == "0.8,1.25" and all(x is not None for x in res["log_a"])
        if arm != "A6":
            good &= isinstance(m, fz.FactorizedEncoderV3) and r["Z_dim"] == 257
        r["pass"] = bool(good)
        ok &= good
        rows[arm] = r
    rows["A6_params_minus_A0"] = rows["A6"]["n_params"] - rows["A0"]["n_params"]
    return {"pass": bool(ok), "arms": rows}


def t_regression(pack_path: Path, pack: dict, ref: Path) -> dict:
    out, ok = {}, True
    for name, argv in (("default", base_argv()), ("lambda_stress_1", base_argv() + ["--lambda-stress", "1"])):
        live = run_steps(parse(argv), pack)
        live.pop("model")
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "ref.pt"
            ref_argv = base_argv()           # the reference code does not know --lambda-stress
            subprocess.run([sys.executable, __file__, "--worker", str(ref), "--pack", str(pack_path), "--argv",
                            json.dumps(ref_argv), "--dump", str(dump)], check=True)
            r = torch.load(dump, weights_only=False)
        out[name] = same(live, r)
        ok &= out[name]["pass"]
    return {"pass": bool(ok), **out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", help="copy of the code at the reference commit (test_loss_arms.sh)")
    ap.add_argument("--ref-commit", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--worker", default="")
    ap.add_argument("--pack", default="")
    ap.add_argument("--argv", default="")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    use_code(REPO)
    with tempfile.TemporaryDirectory() as td:
        pp = Path(td) / "pack.pt"
        synthetic_pack(pp)
        pack = torch.load(pp, weights_only=False)
        res = {"ref_commit": a.ref_commit, "steps": STEPS, "run_dirs": t_run_dirs(), "arms": t_arms(pack),
               "regression": t_regression(pp, pack, Path(a.ref))}
    res["pass"] = all(v["pass"] for k, v in res.items() if isinstance(v, dict))
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"[{k}] {'PASS' if v['pass'] else 'FAIL'}")
    print(f"TOTAL: {'PASS' if res['pass'] else 'FAIL'}")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()

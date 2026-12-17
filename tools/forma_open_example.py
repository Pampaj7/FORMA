#!/usr/bin/env python3
"""FORMA-Open (or FORMA-DGCNN-Open) on GNM Head meshes, through the input pipeline of the evaluation: d_F and d_P of two pairs.

    FORMA_MM_GNM=<path>/gnm_head.npz python3 tools/forma_open_example.py [--seed 0] [--device cpu] [--model open]

Run from the root of the repository. Meshes: two GNM Head identities drawn from the model with ``--seed``, on the working
topology of the producers; A = identity 1 (``original``), B = identity 1 (``remesh``, another discretization),
C = identity 2 (``original``). Each view goes through the same steps as a training or held-out view:
``views.make_view`` (discretization, operators with k_eig 128, ``area_mm2``), the serving of
``consumer.StreamConsumer.materialize`` (global input frame of the checkpoint), then the model as in
``experiments/massive/heldout.py:embed``. Distances with ``fact_paired.distances``: d_P = ||u_i - u_j|| x dp_per_unit,
d_F with the calibrated c of ``experiments/runs/evidence/massive_eval/calib/open.json`` (FORMA-Open) or
``experiments/runs/evidence/dgcnn_open/calib_s1234.json`` (FORMA-DGCNN-Open, ``--model dgcnn-open``).
Only the GNM Head asset is needed (Apache-2.0, official GNM Head release). The canonical frame of GNM is the native one
of ``v3_work/mm`` unless ``FORMA_MM_CANONICAL_JSON`` points to the canonical transforms of the unified space.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "v3_work" / "trainer", ROOT / "v3_work" / "trainer" / "tools", ROOT / "v3_work" / "stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# (weights: state_dict only, hyperparameters of the run, calibration of c)
MODELS = {"open": (ROOT / "weights" / "FORMA-Open" / "epoch230_ema_release.pth", ROOT / "weights" / "FORMA-Open" / "config.json",
                   ROOT / "experiments" / "runs" / "evidence" / "massive_eval" / "calib" / "open.json"),
          "dgcnn-open": (ROOT / "weights" / "FORMA-DGCNN-Open" / "epoch230_ema_s1234_release.pth",
                         ROOT / "weights" / "FORMA-DGCNN-Open" / "config.json",
                         ROOT / "experiments" / "runs" / "evidence" / "dgcnn_open" / "calib_s1234.json")}


def gnm_meshes(seed):
    """(V in the canonical frame, F, mm per unit of V) for identity 1 and identity 2 of ``seed``."""
    import sources as S
    from v3_work.mm import load_for_training
    m = load_for_training("gnm")
    if m.n_verts <= S.V_MAX:           # as sources.MMSource: the patch, or the decimated working topology
        mean, basis, F = m.mean, m.id_basis, m.faces
    else:
        wt = S.work_topology(m)
        mean, basis, F = S._project(m.mean, wt["tri"], wt["bary"]), S._project(m.id_basis, wt["tri"], wt["bary"]), wt["faces"]
    p = m.canonical_params()
    F = F[:, ::-1] if p["flip_faces"] else F
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        V = mean + basis @ m.sample_identity(rng)
        out.append((p["scale"] * (V @ np.asarray(p["R"]).T) + np.asarray(p["t"]), np.ascontiguousarray(F),
                    float(m.frame.mm_per_unit) / float(p["scale"])))
    return out


def serve(arr, meta, args):
    """consumer.StreamConsumer.materialize without rotation or scale augmentation."""
    import torch
    import data_v3 as dv
    import global_v3
    n = int(meta["n"])
    t = {f: torch.from_numpy(np.array(arr[f])) for f in arr}
    ev = t["evecs"].float()
    s = dv._serve({"verts": t["verts"], "faces": t["faces"], "mass": t["mass"], "evals": t["evals"],
                   "evecs": ev.t() if meta["evecs_f"] else ev,
                   "gradX": dv._CompactSparse.from_parts(t["gxi"], t["gxv"], (n, n)),
                   "gradY": dv._CompactSparse.from_parts(t["gyi"], t["gyv"], (n, n))})
    if args.input_norm != "global":
        raise SystemExit("this example covers the global input frame of FORMA-Open and FORMA-DGCNN-Open")
    c, f = global_v3.frame_params(s["verts"], s["faces"], s["mass"], s["evecs"], float(meta["area_mm2"]),
                                  args.area_weights)
    s["verts"] = global_v3.apply(s["verts"], c, f, np.eye(3), args.global_unit_mm).contiguous()
    if args.global_ops == "mm":
        s["mass"], s["evecs"] = global_v3.ops_to_mm(s["mass"], s["evecs"], float(meta["area_mm2"]), args.global_unit_mm)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", choices=sorted(MODELS), default="open")
    a = ap.parse_args()
    import torch
    import factorized_v3 as fz
    import fact_paired
    import views as VW
    from model_v3 import build_model_v3, to_device
    from robustness.model_helpers import forward_model

    CKPT, CONFIG, CALIB = MODELS[a.model]
    cfg = json.loads(CONFIG.read_text())
    args = argparse.Namespace(**cfg)
    dev = torch.device(a.device)
    model = build_model_v3(args, dev)
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    fz.set_output(model, "full")
    smooth = getattr(model, "area_weights", "mass") == "smooth"
    VW.install_grad_vec()                      # as the producers
    (V1, F1, f1), (V2, F2, f2) = gnm_meshes(a.seed)
    Z = []
    for V, F, f, label in ((V1, F1, f1, "original"), (V1, F1, f1, "remesh"), (V2, F2, f2, "original")):
        arr, meta = VW.make_view(V, F, label, 128, "fp32", noise_seed=a.seed, area_factor=f)
        sd = to_device(serve(arr, meta, args), dev, True, smooth)
        with torch.no_grad():
            z, _ = forward_model(model=model, sample_dict=sd, V_in=sd["verts"], return_gate_info=False, add_noise=False)
        Z.append(z.squeeze(0).double().cpu().numpy())
        print("view %-8s n=%5d  area %.0f mm^2  log S %.4f" % (label, meta["n"], meta["area_mm2"], Z[-1][0]))
    Z = np.stack(Z)
    cal = json.loads(CALIB.read_text())
    # fact_paired.distances reads the unit of d_P from the args of a checkpoint file: a temporary one with the config
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"args": cfg}, Path(tmp) / "args.pth")
        d = fact_paired.distances(Z, np.array([0, 0]), np.array([1, 2]), Path(tmp) / "args.pth",
                                  cal=(cal["c_median"], cal["c_ls"]))
    for k, name in enumerate(("same identity, other discretization", "different identity")):
        print("%-38s d_F %.4f  d_P %.4f" % (name, d["form_cal"][k], d["shape"][k]))


if __name__ == "__main__":
    main()

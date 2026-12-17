#!/usr/bin/env python3
"""Per-vertex maps from the FORMA codes (POST HOC, EXPLORATORY): training and selection of the decoders D(u, s) -> â.

    v3_work/unified_gt/run.sh experiments/pervertex/pv_train.py [--models compact,open] [--epochs 400]   (pv.sbatch, train step)

Plan: ``design notes (not included)`` sec. 1-2. Frozen encoders: only the [s, u] embeddings are read. Data: ONLY
the synthetic training and selection data of the generators of each encoder (``pv_data.py``); no development or
Ava-256 data. â = exp(s) · norm(r(x)), norm = centring with the weighted centroid (W of mu) and division by the weighted
centroid size (the construction of z_i in ``train_fr_sr.py``). Truth = a^c_i = a_i - c_i of the neutral shape (mm, robust
rigid towards mu), target only.

  * linear: ridge on the targets z_i (standardized x, free intercept), λ = f · n_train for f in ``RIDGE``;
  * MLP: Linear(257, 512) - GELU - Linear(512, 4434), AdamW (lr 1e-3, wd 1e-4), batch 256, ``--epochs``, seed 1234;
  * loss (MLP) and selection criterion (both): L = mean_i Σ_k W_k ||â_ik - a^c_ik||^2 (mm²) on the neutral views
    without crop of the held-out set; checkpoint = λ (linear) or epoch (MLP) at the minimum.
"Size only" baseline: z̄ = norm(mean of the training z_i).

Outputs: decoders in ``experiments/runs/pervertex/decoders/<model>_{linear.npz,mlp.pt}`` (outside git) and
``experiments/runs/evidence/posthoc/pervertex/selection.json`` (selection curves, held-out RMS per domain, controls).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(REPO / "v3_work/canonical_gt"))

import pv_data as pd_  # noqa: E402  (paths and names, no step executed)
from common import domain_of  # noqa: E402  (v3_work/trainer, bound here: blmm later puts experiments/baselines/common.py)

RUNS = pd_.RUNS
DEC = RUNS / "decoders"
OUT = REPO / "experiments/runs/evidence/posthoc/pervertex"
FR_TRAIN = REPO / "datasets/CANONICAL_GT/train/fr_train.npz"
CS_TRAIN = REPO / "datasets/CANONICAL_GT/train/centroid_size_bfm_ict_gnm.npz"
RIDGE = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
HIDDEN, LR, WD, BATCH, SEED = 512, 1e-3, 1e-4, 256, 1234
MODELS = ("compact", "open")


# ------------------------------------------------------------------------------------------- geometry

_W: dict = {}


def weights() -> np.ndarray:
    """W (1478,) normalized area weights of mu (sum 1), those of FR."""
    if not _W:
        import cgt
        sp = cgt.Canon().sp
        _W.update(W=np.asarray(sp.W, np.float64), sqw=np.sqrt(np.asarray(sp.w, np.float64)), A=float(sp.A),
                  mu=np.asarray(sp.mu, np.float64), F=np.asarray(sp.z["F"], np.int64))
    return _W["W"]


def norm_cfg(R: np.ndarray) -> np.ndarray:
    """(n, 1478, 3) centred with the weighted centroid and at weighted centroid size 1."""
    W = weights()
    Rc = R - np.einsum("v,nvd->nd", W, R)[:, None]
    return Rc / np.sqrt(np.einsum("v,nv->n", W, (Rc ** 2).sum(-1)))[:, None, None]


def wmse(Ahat: np.ndarray, Ac: np.ndarray) -> np.ndarray:
    """(n,) Σ_k W_k ||â_k - a_k||^2 (mm²)."""
    return np.einsum("v,nv->n", weights(), ((Ahat - Ac) ** 2).sum(-1))


# ------------------------------------------------------------------------------------------------ data

def compact_truth(sids: list[str]) -> dict:
    """{sid: (a^c (1478, 3) mm, S)} from fr_train (a weighted by sqrt(w), flattened) and from the train_fr_sr centroids."""
    weights()
    with np.load(CS_TRAIN, allow_pickle=True) as z:
        pos = {str(s): i for i, s in enumerate(z["names"])}
        S, cen = np.asarray(z["S"], np.float64), np.asarray(z["centroid_mm"], np.float64)
    with np.load(FR_TRAIN, allow_pickle=True) as z:
        if [str(s) for s in z["names"]] != list(pos):
            raise SystemExit("fr_train and centroid_size: different names")
        ii = np.asarray([pos[s] for s in sids])
        a = np.asarray(z["a"][ii], np.float64)
    a = a.reshape(len(ii), -1, 3) / _W["sqw"][None, :, None]
    ac = a - cen[ii][:, None]
    cs = np.sqrt(np.einsum("v,nv->n", _W["W"], (ac ** 2).sum(-1)))
    if np.abs(cs / S[ii] - 1).max() > 1e-5:
        raise SystemExit(f"recomputed centroid size differs from the saved one ({np.abs(cs / S[ii] - 1).max():.1e})")
    return {s: (ac[k], S[ii[k]]) for k, s in enumerate(sids)}


def open_truth(tag: str) -> dict:
    """{key: (a^c, S)} from the E8 truth of ``pv_data.py open-truth``."""
    with np.load(RUNS / f"open_{tag}_truth.npz", allow_pickle=True) as z:
        a, S, c, keys = np.asarray(z["a"], np.float64), np.asarray(z["S"]), np.asarray(z["c"]), [str(k) for k in z["key"]]
    ac = a - c[:, None]
    return {k: (ac[i], float(S[i])) for i, k in enumerate(keys)}


def _rows(Z, ident, dom, lab, expr, truth) -> dict:
    Ac = np.stack([truth[k][0] for k in ident])
    return {"X": np.asarray(Z, np.float64), "Ac": Ac, "S": np.asarray([truth[k][1] for k in ident]),
            "ident": np.asarray(ident), "domain": np.asarray(dom), "label": np.asarray(lab), "expr": np.asarray(expr)}


def compact_set(part: str) -> dict:
    """Rows of Compact s1. ``train``: the subset of the plan (5 variants); ``heldout``: the calibration embeddings
    (1,500); ``extra``: crop and rexpr1 of the held-out set (synthetic cases); ``overlap``: the 20 re-staged ones."""
    items = json.loads((pd_.COMPACT_OPS / "items.json").read_text())["items"]
    src = pd_.CALIB_EMB if part == "heldout" else RUNS / "compact_emb/embeddings.npz"
    with np.load(src, allow_pickle=True) as z:
        Z, sub, top = np.asarray(z["Z"], np.float64), [str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]
    names = [f"{s}_GTready_{t}.npz" for s, t in zip(sub, top)]
    want = set(names) if part == "heldout" else set(items["crop"] + items["rexpr1"] if part == "extra" else items[part])
    r = np.asarray([k for k, n in enumerate(names) if n in want])
    if len(r) != len(want):
        raise SystemExit(f"compact {part}: {len(r)} rows instead of {len(want)}")
    ids = [sub[k] for k in r]
    lab = [top[k] for k in r]
    truth = compact_truth(sorted(set(ids)))
    return _rows(Z[r], ids, [domain_of(s) for s in ids], lab,
                 ["expr" if t.startswith("rexpr") else "neutral" for t in lab], truth)


def open_set(part: str) -> dict:
    """Rows of Open: ``train`` (views of the new set) or ``heldout`` (MASSIVE_HELDOUT_OPEN), all the views."""
    with np.load(RUNS / f"open_{part}_emb.npz", allow_pickle=True) as z:
        Z, key, dom, lab, ex = (np.asarray(z[k]) for k in ("Z", "key", "domain", "label", "expr"))
    return _rows(Z, [str(k) for k in key], [str(d) for d in dom], [str(x) for x in lab], [str(x) for x in ex],
                 open_truth(part))


def load_set(model: str, part: str) -> dict:
    return compact_set(part) if model == "compact" else open_set(part)


def clean(D: dict) -> np.ndarray:
    """Neutral views without crop (training and selection)."""
    return (D["label"] != "crop") & (D["expr"] == "neutral")


def subset(D: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in D.items()}


# --------------------------------------------------------------------------------------------- decoder

class Linear:
    def __init__(self, mean, std, B, b):
        self.mean, self.std, self.B, self.b = mean, std, B, b

    def raw(self, X: np.ndarray) -> np.ndarray:
        return (((X - self.mean) / self.std) @ self.B + self.b).reshape(len(X), -1, 3)

    def save(self, p: Path, **extra) -> None:
        np.savez(p, mean=self.mean, std=self.std, B=self.B, b=self.b, **extra)

    @classmethod
    def load(cls, p: Path) -> "Linear":
        with np.load(p) as z:
            return cls(z["mean"], z["std"], z["B"], z["b"])


class MLP:
    def __init__(self, mean, std, state=None):
        import torch
        self.mean, self.std = mean, std
        self.net = torch.nn.Sequential(torch.nn.Linear(len(mean), HIDDEN), torch.nn.GELU(),
                                       torch.nn.Linear(HIDDEN, 3 * len(weights()))).double()
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()

    def raw(self, X: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            return self.net(torch.from_numpy((X - self.mean) / self.std)).numpy().reshape(len(X), -1, 3)

    def save(self, p: Path, **extra) -> None:
        import torch
        torch.save({"mean": self.mean, "std": self.std, "state": self.net.state_dict(), "hidden": HIDDEN, **extra}, p)

    @classmethod
    def load(cls, p: Path) -> "MLP":
        import torch
        d = torch.load(p, map_location="cpu", weights_only=False)
        return cls(d["mean"], d["std"], d["state"])


def decode(dec, X: np.ndarray) -> np.ndarray:
    """â = exp(s) · norm(r(x)), (n, 1478, 3) mm."""
    return np.exp(X[:, 0])[:, None, None] * norm_cfg(dec.raw(X))


def size_only(zbar: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.exp(X[:, 0])[:, None, None] * zbar[None]


def load_decoders(model: str) -> dict:
    with np.load(DEC / f"{model}_linear.npz") as z:
        zbar = np.asarray(z["zbar"])
    return {"linear": Linear.load(DEC / f"{model}_linear.npz"), "mlp": MLP.load(DEC / f"{model}_mlp.pt"), "zbar": zbar}


def fit_linear(T: dict, H: dict) -> tuple[Linear, list]:
    mean, std = T["X"].mean(0), np.maximum(T["X"].std(0), 1e-12)
    Xs = (T["X"] - mean) / std
    Y = (T["Ac"] / T["S"][:, None, None]).reshape(len(Xs), -1)       # z_i, at size 1
    Ym = Y.mean(0)
    G, R = Xs.T @ Xs, Xs.T @ (Y - Ym)
    curve, best = [], None
    for f in RIDGE:
        B = np.linalg.solve(G + f * len(Xs) * np.eye(len(G)), R)
        dec = Linear(mean, std, B, Ym)
        lh, lt = float(wmse(decode(dec, H["X"]), H["Ac"]).mean()), float(wmse(decode(dec, T["X"]), T["Ac"]).mean())
        curve.append({"lambda_over_n": f, "heldout_mse_mm2": lh, "train_mse_mm2": lt})
        if best is None or lh < best[0]:
            best = (lh, dec)
    return best[1], curve


def fit_mlp(T: dict, H: dict, epochs: int) -> tuple[MLP, list]:
    import torch
    torch.manual_seed(SEED)
    mean, std = T["X"].mean(0), np.maximum(T["X"].std(0), 1e-12)
    dec = MLP(mean, std)
    net = dec.net
    W = torch.from_numpy(weights())
    Xt = torch.from_numpy((T["X"] - mean) / std)
    At, st = torch.from_numpy(T["Ac"]), torch.from_numpy(T["X"][:, 0])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(SEED)

    def loss_of(xb, ab, sb):
        R = net(xb).reshape(len(xb), -1, 3)
        Rc = R - torch.einsum("v,nvd->nd", W, R)[:, None]
        Z = Rc / torch.sqrt(torch.einsum("v,nv->n", W, (Rc ** 2).sum(-1)))[:, None, None]
        return torch.einsum("v,nv->n", W, ((torch.exp(sb)[:, None, None] * Z - ab) ** 2).sum(-1)).mean()

    curve, best = [], (np.inf, None, -1)
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        tot = 0.0
        for k in range(0, len(perm), BATCH):
            b = perm[k:k + BATCH]
            loss = loss_of(Xt[b], At[b], st[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        net.eval()
        lh = float(wmse(decode(dec, H["X"]), H["Ac"]).mean())
        curve.append({"epoch": ep, "heldout_mse_mm2": lh, "train_mse_mm2": tot / len(perm)})
        if lh < best[0]:
            best = (lh, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return dec, curve


def by_domain(dec, D: dict) -> dict:
    e = np.sqrt(wmse(decode(dec, D["X"]), D["Ac"]))
    return {d: {"n": int((D["domain"] == d).sum()), "rms_median_mm": float(np.median(e[D["domain"] == d]))}
            for d in sorted(set(D["domain"]))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--epochs", type=int, default=400)
    a = p.parse_args()
    DEC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rep_path = OUT / "selection.json"
    rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    for model in a.models.split(","):
        t0 = time.time()
        T, H = load_set(model, "train"), load_set(model, "heldout")
        T, H = subset(T, clean(T)), subset(H, clean(H))
        if set(T["ident"]) & set(H["ident"]) and model == "compact":
            raise SystemExit("compact: identities shared between training and held-out")
        zbar = norm_cfg((T["Ac"] / T["S"][:, None, None]).mean(0)[None])[0]
        lin, cl = fit_linear(T, H)
        lin.save(DEC / f"{model}_linear.npz", zbar=zbar)
        mlp, cm = fit_mlp(T, H, a.epochs)
        mlp.save(DEC / f"{model}_mlp.pt", zbar=zbar)
        b_lin = min(cl, key=lambda r: r["heldout_mse_mm2"])
        b_mlp = min(cm, key=lambda r: r["heldout_mse_mm2"])
        base = float(wmse(size_only(zbar, H["X"]), H["Ac"]).mean())
        rep[model] = {
            "n_train_views": int(len(T["X"])), "n_train_identities": int(len(set(T["ident"]))),
            "n_heldout_views": int(len(H["X"])), "n_heldout_identities": int(len(set(H["ident"]))),
            "train_by_domain": {d: int((T["domain"] == d).sum()) for d in sorted(set(T["domain"]))},
            "heldout_by_domain": {d: int((H["domain"] == d).sum()) for d in sorted(set(H["domain"]))},
            "linear": {"selected_lambda_over_n": b_lin["lambda_over_n"], "heldout_mse_mm2": b_lin["heldout_mse_mm2"],
                       "curve": cl, "heldout_rms_by_domain": by_domain(lin, H)},
            "mlp": {"selected_epoch": b_mlp["epoch"], "heldout_mse_mm2": b_mlp["heldout_mse_mm2"], "epochs": a.epochs,
                    "curve": cm, "heldout_rms_by_domain": by_domain(mlp, H)},
            "size_only_heldout_mse_mm2": base, "seconds": time.time() - t0,
            "recipe": {"ridge": RIDGE, "hidden": HIDDEN, "lr": LR, "wd": WD, "batch": BATCH, "seed": SEED}}
        rep_path.write_text(json.dumps(rep, indent=1) + "\n")
        print(f"[pv-train] {model}: linear λ/n {b_lin['lambda_over_n']} mse {b_lin['heldout_mse_mm2']:.3f} mm², MLP "
              f"epoch {b_mlp['epoch']} mse {b_mlp['heldout_mse_mm2']:.3f}, size only {base:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

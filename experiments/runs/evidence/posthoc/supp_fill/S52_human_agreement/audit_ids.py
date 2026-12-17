#!/usr/bin/env python3
"""Audit (POST HOC): the 100 GNM identities of the human study against the training and calibration identities of
FORMA-DGCNN (Compact recipe, seeds 1234 / 2345 / 3456) and of FORMA-DGCNN-Open (seeds 1234 / 2345), by intersection of
lists read from the records of the runs, not deduced from the recipe.

    srun -p <partition> --cpus-per-task=4 --mem=16G --time=30 experiments/run.sh experiments/runs/evidence/posthoc/supp_fill/S52_human_agreement/audit_ids.py

For every set two intersections:
- by name: the aliases of the study (``id975000``-``id975099`` of ha.py, ``gnm0000``-``gnm0099`` of hs2,
  ``id920000``-``id920099`` of the zero-shot pool, which has the same coefficients) against the ids of the list;
- by coefficients: the 170 GNM coefficients of every identity of the list against those of the study
  (``gt/identities.npz``); coincident = L2 distance < 1e-6, the minimum distance is also reported.
Lists: Compact, ``train`` of the ``split_json`` and ``data_spec`` of the ``config.json`` of every run, split between the tars
of the index of the spec and the view folders; GNM weights from the manifests of the tars (``GNM_DISTILL``); calibration =
subjects of the ``embeddings.npz`` of the ``calib.json`` of the seed. Open: ``gnm`` groups of the ``views_used`` records (seed
of the group, identity regenerated with ``sample_coefficients`` as ``make_group``: first draw, groups all
``pure``), rule checked against the ``zid`` of the held-out shards; calibration = ``gnm`` groups of the held-out ring
read from ``me_calib.HELDOUT`` of the frozen code of the run (``zid`` from the shards).
Output: ``audit_ids.json`` next to it (only counts and aggregated distances; no response of the study).
"""
from __future__ import annotations

import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO), str(REPO / "v3_work/stream")]
from v3_work.mm.model import sample_coefficients  # noqa: E402
from ring import ShardReader  # noqa: E402

STUDY = REPO / "datasets/HUMAN_STUDY_V2/gt/identities.npz"
GNM_TARS = REPO / "datasets/GNM_DISTILL/shards"
C3F = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_runs"
CALIB = REPO / "experiments/runs/evidence/backbone_ablation/compact/calib"
COMPACT = {1234: "factorizeddgcnnpure", 2345: "factorizeddgcnnpure_s2345", 3456: "factorizeddgcnnpure_s3456"}
OPEN = {1234: "release_open_dgcnn_geom", 2345: "release_open_dgcnn_geom_s2345"}
MR = REPO / "experiments/runs/massive_release"
TOL = 1e-6
SUBJ = re.compile(r"^(id\d+)_")
ALIASES = ({f"id{975000 + k}" for k in range(100)} | {f"gnm{k:04d}" for k in range(100)}
           | {f"id{920000 + k}" for k in range(100)})


def min_dist(Zs: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Per identity of the study, the minimum L2 distance from the rows of X (as ``ha._min_dist``)."""
    out = np.full(len(Zs), np.inf)
    for i in range(0, len(X), 20000):
        B = X[i:i + 20000]
        d2 = (Zs ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * Zs @ B.T
        out = np.minimum(out, np.sqrt(np.clip(d2, 0, None)).min(1))
    return out


def coef(Zs, X) -> dict:
    d = min_dist(Zs, np.asarray(X, np.float64))
    return {"n_coef": int(len(X)), "coincident_lt_1e-6": int((d < TOL).sum()), "min_dist": float(d.min()),
            "median_min_dist": float(np.median(d))}


def subjects(names) -> set:
    out = set()
    for n in names:
        m = SUBJ.match(Path(str(n)).name)
        assert m, n
        out.add(m.group(1))
    return out


def gnm_weights() -> dict:
    W = {}
    for tar in sorted(GNM_TARS.glob("gnm_shard_*.tar")):
        with tarfile.open(tar) as t:
            for rec in json.load(t.extractfile("manifest.json"))["identities"]:
                W[rec["sid"]] = np.asarray(rec["weights"], np.float64)
    return W


def compact(seed: int, Zs, W) -> dict:
    run = next((C3F / COMPACT[seed]).glob("v3_*/config.json"))
    a = json.loads(run.read_text())["args"]
    assert int(a["seed"]) == seed, (run, a["seed"])
    split = json.loads(Path(a["split_json"]).read_text())
    spec = json.loads(Path(a["data_spec"]).read_text())
    train = set(split["train"])
    assert len(train) == len(split["train"])
    # where the run finds every subject: tar of the index (gnm_shard -> GNM_DISTILL) or view folders
    ix = np.load(spec["tar_index"], allow_pickle=True)
    tars = [Path(str(t)).name for t in ix["tars"]]
    by_tar = {}
    for n, ti in zip(ix["names"], ix["tar_id"]):
        by_tar.setdefault(SUBJ.match(str(n)).group(1), set()).add(tars[int(ti)])
    spec_tars = {Path(t).name: Path(t).resolve() for t in spec["tars"]}
    gnm_res = {n for n, p in spec_tars.items() if p.parent == GNM_TARS.resolve()}
    views = {str(v): subjects(p.name for p in Path(v).iterdir() if p.suffix == ".npz") for v in spec["views"]}
    part = Counter()
    gnm_train = set()
    for s in train:
        ts = by_tar.get(s, set()) & set(spec_tars)
        vs = [v for v, ss in views.items() if s in ss]
        if ts and ts <= gnm_res:
            part["tar GNM_DISTILL"] += 1
            gnm_train.add(s)
        elif ts:
            part["other tars (SCALE_ALL shard_*)"] += 1
        elif vs:
            part[f"viste {Path(vs[0]).parent.name}/{Path(vs[0]).name}"] += 1
        else:
            part["not found"] += 1
    assert gnm_train <= set(W), "subjects from the GNM tars without weights in the manifests"
    assert not ({s for s in train if s in W} - gnm_train), "ids with GNM weights read from another tar"
    cal = json.loads((CALIB / f"factorizeddgcnnpurenative_s{seed}" / "calib.json").read_text())
    assert Path(cal["checkpoint"]).resolve().parent.parent == run.parent.resolve(), (cal["checkpoint"], run)
    with np.load(cal["embeddings"], allow_pickle=True) as z:
        cs = {str(x) for x in z["subjects"]}
    gnm_cal = {s for s in cs if s in W}
    return {"run": str(run.parent.relative_to(REPO)), "split_json": str(Path(a["split_json"]).relative_to(REPO)),
            "data_spec": str(Path(a["data_spec"]).relative_to(REPO)),
            "train": {"n_ids": len(train), "by_source": dict(part), "n_gnm": len(gnm_train),
                      "name_intersection": len(train & ALIASES), **coef(Zs, [W[s] for s in sorted(gnm_train)])},
            "calibration": {"embeddings": str(Path(cal["embeddings"]).relative_to(REPO)), "n_ids": len(cs),
                            "n_gnm": len(gnm_cal), "declared_gnm": cal["heldout_subjects"]["gnm"],
                            "name_intersection": len(cs & ALIASES), "train_overlap": len(cs & train),
                            **coef(Zs, [W[s] for s in sorted(gnm_cal)])}}


def regen(seed) -> np.ndarray:
    """Identity of a pure group: first draw of its generator (``make_group`` / ``_group_body``)."""
    return sample_coefficients(np.random.default_rng(np.random.SeedSequence([int(x) for x in seed])), 170)


def heldout_gnm(root: Path) -> tuple[list, np.ndarray, float]:
    """gnm groups of the held-out ring: keys, zid and maximum gap zid - regenerated from the seed of ``prov``."""
    keys, Z, err = [], [], 0.0
    for p in sorted((root / "ring" / "shards").glob("*.shard")):     # as Ring.seqs, without creating folders
        rd = ShardReader(p)
        for g, hg in enumerate(rd.groups):
            if hg["domain"] != "gnm":
                continue
            z = rd.zid(g)
            assert z is not None, (p, g)
            keys.append(hg["key"])
            Z.append(np.asarray(z, np.float64))
            err = max(err, float(np.abs(regen(hg["prov"]["seed"]) - Z[-1]).max()))
    return keys, np.asarray(Z), err


def open_run(seed: int, Zs, ss_study) -> dict:
    rd = MR / OPEN[seed]
    run = next((rd / "runs").glob("*/views_used")).parent
    a = json.loads((run / "config.json").read_text())["args"]
    assert int(a["seed"]) == seed and a["stream_log_views"], run
    prod = json.loads((rd / "node0" / "producers.json").read_text())
    assert prod["mm_aug"] == {} and set(prod["views_by_origin"]) == {"pure"}, prod["views_by_origin"]
    seeds, nolog, rows, seed0 = set(), 0, 0, Counter()
    files = sorted((run / "views_used").glob("rank*_e*.npz"))
    for f in files:
        with np.load(f) as z:
            dom = z["domain_vocab"][z["domain"]] if "domain_vocab" in z.files else z["domain"]
            g = dom == "gnm"
            rows += int(g.sum())
            nolog += int((g & (z["seed0"] < 0)).sum())
            k = g & (z["seed0"] >= 0)
            seeds.update(zip(z["seed0"][k].tolist(), z["seed1"][k].tolist(), z["seed2"][k].tolist()))
    seed0.update(s[0] for s in seeds)
    X = np.stack([regen(s) for s in sorted(seeds)])
    # seeds that give the same state of the generator of the study (SeedSequence(1234)): e.g. (1234, 0, 0)
    same_state = sum(np.array_equal(np.random.SeedSequence(list(s)).generate_state(4), ss_study) for s in seeds)
    # calibration: the held-out ring that the frozen code of the run reads (me_calib.HELDOUT)
    src = (rd / "code" / "experiments/massive_eval/me_calib.py").read_text()
    hrel = re.search(r'^HELDOUT = REPO / "([^"]+)"', src, re.M).group(1)
    keys, Zh, err = heldout_gnm(REPO / hrel)
    return {"run": str(run.relative_to(REPO)),
            "train": {"views_used_files": len(files), "gnm_view_rows": rows, "gnm_rows_without_seed": nolog,
                      "n_gnm_groups": len(seeds), "seed0_values": sorted(seed0),
                      "seeds_with_study_generator_state": int(same_state), **coef(Zs, X)},
            "calibration": {"heldout": hrel, "source_line": f"{OPEN[seed]}/code/experiments/massive_eval/me_calib.py",
                            "n_gnm": len(keys), "name_intersection": len(set(keys) & ALIASES),
                            "zid_vs_regen_max_abs": err, **coef(Zs, Zh)}}


def main() -> None:
    with np.load(STUDY) as z:
        Zs = np.asarray(z["z"], np.float64)
    assert Zs.shape == (100, 170)
    # rule of the study (hs2.identity_weights): default_rng(1234).normal, not truncated
    assert np.array_equal(np.random.default_rng(1234).normal(0.0, 1.0, size=(100, 170)), Zs)
    ss_study = np.random.SeedSequence(1234).generate_state(4)
    # the sampler of the stream with the state of the generator of the study: how close it gets to the 100 identities
    probe = {"(1234,0,0)_same_state_as_1234": bool(np.array_equal(
                 np.random.SeedSequence([1234, 0, 0]).generate_state(4), ss_study)),
             "stream_sampler_from_rng1234": coef(Zs, [regen((1234,))]),
             "plain_normal_from_rng1234": coef(Zs, [sample_coefficients(np.random.default_rng(1234), 170, tails=False,
                                                                         trunc=0)])}
    W = gnm_weights()
    rep = {"label": "POST HOC, audit", "study": {"n": len(Zs), "k": Zs.shape[1], "aliases": len(ALIASES)},
           "gnm_distill_ids_with_weights": len(W), "generator_probe": probe,
           "forma_dgcnn_compact": {f"s{s}": compact(s, Zs, W) for s in COMPACT},
           "forma_dgcnn_open": {}}
    hk, Zh, err = heldout_gnm(REPO / "datasets/MASSIVE_HELDOUT_OPEN")
    rep["massive_heldout_open_gnm (not read by DGCNN-Open calibration)"] = {"n_gnm": len(hk),
                                                                           "zid_vs_regen_max_abs": err, **coef(Zs, Zh)}
    for s in OPEN:
        rep["forma_dgcnn_open"][f"s{s}"] = open_run(s, Zs, ss_study)
    (HERE / "audit_ids.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

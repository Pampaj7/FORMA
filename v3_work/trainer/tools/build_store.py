#!/usr/bin/env python3
"""mmap store of the operators of a split: computed ONCE, read by all the runs (data_v3.MmapStore).

    experiments/run.sh v3_work/trainer/tools/build_store.py --spec <spec.json> --split <split.json> --out <dir> \
        --prepass-proc 120 --workers 32 --shards 64

1. subjects: train + online_eval + online_eval_extra of the split; meshes: all those of the spec (views and tars);
2. pre-pass of the tar meshes (v3_work/trainer/prepass_v3.py: experiments/data_scale/prepass_ops.py with the vectorized
   build_grad of E9) in <out>/ops_tmp; the views are read where they are;
3. each mesh goes through the frozen loader (GTReadyDatasetNPZ: centre and maxabs, normalized eigenvalues,
   scaled gradients) and is written in the compact cache format (faces and COO indices int32, no L) in
   <out>/shards/shard_NNN.bin, arrays aligned to 64 bytes; <out>/index.npz with name, shard, offset and shapes;
4. verification: ``--verify`` random meshes read from the store against the loader, tensor by tensor (they must coincide);
5. <out>/ops_tmp is deleted (unless --keep-ops). Restartable: pre-pass and shards already written are skipped.

``--geom-only`` (``_pure`` backbones, experiments/point_variants/PREREG_point.md): no pre-pass nor operators. Verts and faces
as the frozen loader serves them (for the tars: vertex centre and area 1 of the ``areanorm`` pre-pass, in float32; then
centre and maxabs of the loader), read directly from the tar members (``tar_index``) and from the views; mass = barycentric
areas of the vertices (needed only for the serving centre, which the _pure ones cancel); k, nx, ny = 0. The verification
compares verts and faces with the loader: views read where they were, tars pre-passed again (ops_areanorm) in a temporary
folder.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
TRAINER = THIS.parent
REPO = TRAINER.parents[1]
sys.path.insert(0, str(TRAINER))

ALIGN = 64


def load_one(path: Path):
    """GTReadyDatasetNPZ.__getitem__ on a single file (same code, no copy of the loader)."""
    import common  # noqa: F401
    from dataset_gtready import GTReadyDatasetNPZ
    ds = GTReadyDatasetNPZ.__new__(GTReadyDatasetNPZ)
    ds.data_dir, ds.files, ds.verbose = str(path.parent), [path.name], False
    return ds[0]


def compact_arrays(s) -> dict:
    """Arrays to write. evecs in the loader layout: in column order (stride (1, n), the case of views and
    pre-pass) evecs.T is written, (k, n) contiguous, with ``evecs_f`` = True (data_v3.store_shapes)."""
    gx, gy = s["gradX"].coalesce(), s["gradY"].coalesce()
    ev = s["evecs"]
    ef = ev.dim() == 2 and ev.shape[1] > 1 and ev.stride() == (1, ev.shape[0])
    return {"verts": s["verts"].numpy().astype(np.float32, copy=False),
            "faces": s["faces"].numpy().astype(np.int32),
            "mass": s["mass"].numpy().astype(np.float32, copy=False),
            "evals": s["evals"].numpy().astype(np.float32, copy=False),
            "evecs": (ev.t() if ef else ev).numpy().astype(np.float32, copy=False), "evecs_f": bool(ef),
            "gxi": gx.indices().numpy().astype(np.int32), "gxv": gx.values().numpy().astype(np.float32, copy=False),
            "gyi": gy.indices().numpy().astype(np.int32), "gyv": gy.values().numpy().astype(np.float32, copy=False)}


def geom_arrays(src: str) -> dict:
    """--geom-only: ``src`` = path of a view, or ``tar:<tar>:<offset>:<size>`` (member with V/F)."""
    import io
    import torch
    import area_v3
    sys.path.insert(0, str(REPO / "v2_work/potential"))
    from potential_operators import load_mesh
    if src.startswith("tar:"):
        tar, off, size = src[4:].rsplit(":", 2)
        with open(tar, "rb") as fh:
            fh.seek(int(off))
            V, F = load_mesh(io.BytesIO(fh.read(int(size))))
        # == prepass_ops.ops_areanorm (without canon: refused in main)
        tri = V[F]
        A = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
        if not np.isfinite(A) or A <= 0:
            raise ValueError(f"{src}: invalid area {A}")
        V = ((V - V.mean(0)) / np.sqrt(A)).astype(np.float32)
    else:
        with np.load(src, allow_pickle=False) as z:
            V, F = z["verts"], z["faces"]
    # == GTReadyDatasetNPZ.__getitem__: vertex centre and maxabs, in float64
    V = V.astype(np.float64)
    V = V - V.mean(axis=0, keepdims=True)
    sc = np.max(np.abs(V))
    V = (V / sc if sc > 1e-6 else V * 0.0).astype(np.float32)
    F = np.asarray(F).astype(np.int32)
    n = V.shape[0]
    mass = area_v3.lumped_areas(torch.from_numpy(V), torch.from_numpy(F)).numpy()
    return {"verts": V, "faces": F, "mass": mass, "evals": np.zeros(0, np.float32), "evecs": np.zeros((n, 0), np.float32),
            "evecs_f": False, "gxi": np.zeros((2, 0), np.int32), "gxv": np.zeros(0, np.float32),
            "gyi": np.zeros((2, 0), np.int32), "gyv": np.zeros(0, np.float32)}


def build_shard(task):
    k, items, out, geom = task
    import torch
    torch.set_num_threads(1)      # one thread per worker: with the default threads the workers compete for the cores
    import data_v3 as dv
    path = out / "shards" / f"shard_{k:03d}.bin"
    meta_path = out / "shards" / f"shard_{k:03d}.json"
    if path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())
    tmp = path.with_suffix(".bin.tmp")
    rows = []
    with open(tmp, "wb") as fh:
        pos = 0
        for name, src in items:
            arr = geom_arrays(src) if geom else compact_arrays(load_one(Path(src)))
            row = {"name": name, "n": arr["verts"].shape[0], "m": arr["faces"].shape[0], "k": arr["evals"].shape[0],
                   "nx": arr["gxv"].shape[0], "ny": arr["gyv"].shape[0], "evecs_f": arr["evecs_f"]}
            for f, dt in dv.STORE_FIELDS:
                pad = (-pos) % ALIGN
                if pad:
                    fh.write(b"\0" * pad)
                    pos += pad
                b = np.ascontiguousarray(arr[f], dtype=dt).tobytes()
                row[f"off_{f}"] = pos
                fh.write(b)
                pos += len(b)
            rows.append(row)
    os.replace(tmp, path)
    meta = {"shard": k, "bytes": pos, "rows": rows}
    meta_path.write_text(json.dumps(meta))
    return meta


def verify(out: Path, srcs: dict, n: int, seed: int = 0) -> dict:
    import torch
    import data_v3 as dv
    st = dv.MmapStore(out)
    rng = np.random.default_rng(seed)
    avail = [i for i, nm in enumerate(st.names) if Path(srcs.get(nm, "")).exists()]
    if not avail:
        return {"n_checked": 0, "note": "sources no longer present (ops_tmp deleted): verification already done"}
    pick = rng.choice(np.asarray(avail), size=min(n, len(avail)), replace=False)
    worst = 0.0
    for i in pick:
        name = st.names[int(i)]
        ref = load_one(Path(srcs[name]))
        got = dv._serve(st.compact_sample(int(i)))
        for key in ("verts", "mass", "evals", "evecs"):
            worst = max(worst, float((ref[key] - got[key]).abs().max()))
            # also the layout: under TF32 the stride changes the kernel and hence the roundings
            assert ref[key].dtype == got[key].dtype and ref[key].stride() == got[key].stride(), \
                (name, key, ref[key].dtype, got[key].dtype, ref[key].stride(), got[key].stride())
        assert torch.equal(ref["faces"], got["faces"]), name
        for key in ("gradX", "gradY"):
            a, b = ref[key].coalesce(), got[key]
            assert torch.equal(a.indices(), b.indices()) and torch.equal(a.values(), b.values()), (name, key)
    return {"n_checked": int(len(pick)), "max_abs_dense": worst, "dense_strides_identical": True,
            "sparse_identical": True}


def verify_geom(out: Path, srcs: dict, n: int, seed: int = 0) -> dict:
    """--geom-only: verts and faces of the store = those of the loader (views read where they were, tars pre-passed again)."""
    import tempfile
    import torch
    import data_v3 as dv
    sys.path.insert(0, str(REPO / "experiments/data_scale"))
    from prepass_ops import ops_areanorm
    st = dv.MmapStore(out)
    rng = np.random.default_rng(seed)
    kinds = {"view": [], "tar": []}
    for i, nm in enumerate(st.names):
        kinds["tar" if srcs[nm].startswith("tar:") else "view"].append(i)
    worst, worst_mass, checked = 0.0, 0.0, {}
    with tempfile.TemporaryDirectory() as tmp:
        for kind, idx in kinds.items():
            pick = rng.choice(np.asarray(idx), size=min(n, len(idx)), replace=False) if idx else []
            checked[kind] = int(len(pick))
            for i in pick:
                name, src = st.names[int(i)], srcs[st.names[int(i)]]
                if kind == "tar":
                    tar, off, size = src[4:].rsplit(":", 2)
                    with open(tar, "rb") as fh:
                        fh.seek(int(off))
                        raw = fh.read(int(size))
                    (Path(tmp) / "src").mkdir(exist_ok=True)
                    (Path(tmp) / "src" / name).write_bytes(raw)          # the name gives the domain (canon off)
                    ops_areanorm(Path(tmp) / "src" / name, Path(tmp) / name)
                    src = str(Path(tmp) / name)
                ref = load_one(Path(src))
                got = dv._serve(st.compact_sample(int(i)))
                worst = max(worst, float((ref["verts"] - got["verts"]).abs().max()))
                # mass of the operators at area 1 (pre-pass), this one at the loader scale: compared normalized
                rm, gm = ref["mass"] / ref["mass"].sum(), got["mass"] / got["mass"].sum()
                worst_mass = max(worst_mass, float((rm - gm).abs().max() / rm.abs().max()))
                assert torch.equal(ref["faces"], got["faces"]), name
                if kind == "tar":
                    Path(src).unlink()
    return {"n_checked": checked, "max_abs_verts": worst, "max_rel_mass_vs_operators": worst_mass,
            "faces_identical": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prepass-proc", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shards", type=int, default=64)
    ap.add_argument("--verify", type=int, default=100)
    ap.add_argument("--keep-ops", action="store_true")
    ap.add_argument("--tolerate", type=int, default=0, help="meshes without operators allowed (excluded from the store)")
    ap.add_argument("--geom-only", action="store_true", help="only verts, faces and areas, no operator (_pure backbones)")
    a = ap.parse_args()
    import data_v3 as dv
    from common import split_name
    t0 = time.time()
    spec = json.loads(a.spec.read_text())
    split = json.loads(a.split.read_text())
    subjects = set(split["train"]) | set(split.get("online_eval", [])) | \
        {s for ids in (split.get("online_eval_extra") or {}).values() for s in ids}
    sources = dv.collect_sources(spec)
    names = sorted(n for n in sources if split_name(n)[0] in subjects)
    tar_subj = sorted({split_name(n)[0] for n in names if sources[n][0] == "tar"})
    print(f"[store] {len(subjects)} subjects, {len(names)} meshes ({sum(sources[n][0] == 'tar' for n in names)} from the tars, "
          f"{len(tar_subj)} subjects to pre-pass) -> {a.out}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "shards").mkdir(exist_ok=True)
    ops = a.out / "ops_tmp"
    if a.geom_only:
        if spec.get("canon"):
            raise SystemExit("--geom-only: canon not supported (the pre-pass rotation is not replicated)")
        sys.path.insert(0, str(REPO / "experiments/data_scale"))
        from cache_budget import load_index
        ti = load_index(Path(spec["tar_index"]))
        pos = {str(x): j for j, x in enumerate(ti["names"])}
        tdir = {str(Path(t).name): str(t) for t in spec["tars"]}
        srcs = {}
        for n in names:
            if sources[n][0] == "view":
                srcs[n] = sources[n][1]
            else:
                j = pos[n]
                tar = tdir[str(ti["tars"][int(ti["tar_id"][j])])]
                srcs[n] = f"tar:{tar}:{int(ti['offset'][j])}:{int(ti['size'][j])}"
    elif tar_subj and not (a.out / "index.npz").exists():
        subj_file = a.out / "prepass_subjects.txt"
        subj_file.write_text("\n".join(tar_subj) + "\n")
        tars = sorted({sources[n][1] for n in names if sources[n][0] == "tar"})
        cmd = [sys.executable, str(TRAINER / "prepass_v3.py"), "--out-dir", str(ops), "--subjects", str(subj_file),
               "--convention", spec.get("convention", "areanorm"), "--n-proc", str(a.prepass_proc), "--tars", *tars]
        if spec.get("tar_index"):
            cmd += ["--tar-index", spec["tar_index"]]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        t1 = time.time()
        with open(a.out / "prepass.log", "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"[store] pre-pass rc={rc} in {time.time() - t1:.0f}s", flush=True)
        if rc not in (0, 1):     # 1 = some meshes failed: counted below, against --tolerate
            raise SystemExit(f"pre-pass failed (rc={rc}), log in {a.out / 'prepass.log'}")
    if not a.geom_only:
        srcs = {n: (sources[n][1] if sources[n][0] == "view" else str(ops / n)) for n in names}
    missing = [n for n in names if not a.geom_only and not Path(srcs[n]).exists()]
    if missing and not (a.out / "index.npz").exists():
        if len(missing) > a.tolerate:
            raise SystemExit(f"{len(missing)} meshes without operators > --tolerate {a.tolerate} (first {missing[0]}), "
                             f"log in {a.out / 'prepass.log'}")
        # as the trainer's --prepass-tolerate: out of the store, hence never sampled
        print(f"[store] WARNING: {len(missing)} meshes without operators, excluded: {missing[:10]}", flush=True)
        (a.out / "missing.json").write_text(json.dumps(missing, indent=1))
        names = [n for n in names if n not in set(missing)]
    if not (a.out / "index.npz").exists():
        S = int(a.shards)
        tasks = [(k, [(n, srcs[n]) for n in names[k::S]], a.out, a.geom_only) for k in range(S)]
        t1 = time.time()
        os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            metas = list(ex.map(build_shard, tasks))
        rows = sorted((dict(r, shard=m["shard"]) for m in metas for r in m["rows"]), key=lambda r: r["name"])
        idx = {"names": np.asarray([r["name"] for r in rows]), "shard": np.asarray([r["shard"] for r in rows], np.int16)}
        for key in ("n", "m", "k", "nx", "ny"):
            idx[key] = np.asarray([r[key] for r in rows], np.int64)
        idx["evecs_f"] = np.asarray([r["evecs_f"] for r in rows], np.int8)
        for f, _ in dv.STORE_FIELDS:
            idx[f"off_{f}"] = np.asarray([r[f"off_{f}"] for r in rows], np.int64)
        np.savez(a.out / "index.tmp.npz", **idx)
        os.replace(a.out / "index.tmp.npz", a.out / "index.npz")
        gib = sum(m["bytes"] for m in metas) / 2 ** 30
        print(f"[store] {len(rows)} meshes in {S} shards, {gib:.1f} GiB, in {time.time() - t1:.0f}s", flush=True)
    check = verify_geom(a.out, srcs, a.verify) if a.geom_only else verify(a.out, srcs, a.verify)
    print(f"[store] verification: {check}", flush=True)
    miss_path = a.out / "missing.json"
    manifest = {"spec": str(a.spec), "split": str(a.split), "n_subjects": len(subjects),
                "n_meshes": len(np.load(a.out / "index.npz")["names"]),
                "missing": json.loads(miss_path.read_text()) if miss_path.exists() else [],
                "prepass": ("none (--geom-only: verts and faces of the loader, mass = barycentric areas, no operator)"
                            if a.geom_only else
                            "prepass_v3.py (vectorized build_grad of E9), --convention " + spec.get("convention", "areanorm")),
                "format": "compact cache of data_v3 (int32, no L), loader GTReadyDatasetNPZ", "verify": check,
                "seconds": time.time() - t0, "host": os.uname().nodename}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if not a.keep_ops and ops.exists():
        import shutil
        shutil.rmtree(ops, ignore_errors=True)
    print("[store] OK", flush=True)


if __name__ == "__main__":
    main()

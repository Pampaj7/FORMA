#!/usr/bin/env python3
"""Statismo HDF5 (BFM 2019) -> npz, once per file: the repo venv has no h5py.

    singularity exec <local-path> \\
        python3 -I v3_work/mm/bfm2019_convert.py external_data/bfm2019/model2019_bfm.h5 [...]

The TensorFlow container has h5py 3.10 and numpy; the PyTorch one of the jobs (experiments/env.sh) does not, and nothing
is installed in the shared venv. Writes ``<name>.npz`` next to the ``.h5`` (``external_data/``
is ignored by git: it is a derivative of the model, non-commercial license, never in the repo). Each
dataset becomes a key with the HDF5 path and ``/`` -> ``__`` (``shape__model__mean``); the
strings stay strings. ``v3_work/mm/loaders.load_bfm2019`` reads only the npz.
"""

import sys
from pathlib import Path

import h5py
import numpy as np


def convert(path: Path) -> Path:
    out = {}
    with h5py.File(path, "r") as h:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                v = obj[()]
                if isinstance(v, bytes):
                    v = v.decode("utf-8", errors="replace")
                v = np.asarray(v)
                if v.dtype.kind in "SO":     # h5py strings: dtype with metadata, which np.load refuses
                    v = np.asarray([x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x)
                                    for x in v.ravel()]).reshape(v.shape)
                out[name.replace("/", "__")] = np.asarray(v, dtype=np.dtype(v.dtype.str))
        h.visititems(visit)
    dst = path.with_suffix(".npz")
    np.savez(dst, **out)
    print(f"{path.name}: {len(out)} dataset -> {dst}")
    for k in sorted(out):
        v = out[k]
        print(f"  {k}: {v.dtype} {v.shape}" + (f" = {str(v)[:120]!r}" if v.dtype.kind in "US" else ""))
    return dst


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        convert(Path(arg))

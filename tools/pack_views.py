#!/usr/bin/env python3
"""Pack the per-shard view logs of a streamed training run (``views_used/*.npz``) into one compressed npz, and back.

    python3 pack_views.py pack   <views_used dir> <pack.npz>   # all files in one npz
    python3 pack_views.py check  <views_used dir> <pack.npz>   # every array of every file byte-identical
    python3 pack_views.py unpack <pack.npz> <dir>              # one .npz per original file

The pack is lossless: ``files`` holds the original file names (sorted), ``keys`` the array names in their original
order, and for every key K, ``K`` holds the arrays of all files concatenated along axis 0 and ``K__rows`` the number of
rows each file contributes. Every file must have the same keys, in the same order, with the same dtype per key.
Requires numpy.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def pack(src, out):
    files = sorted(Path(src).glob("*.npz"))
    if not files:
        raise SystemExit("%s: no .npz files" % src)
    cols, keys, dtypes = {}, None, None
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            if keys is None:
                keys = list(z.files)
                dtypes = {k: z[k].dtype for k in keys}
                cols = {k: [] for k in keys}
            if list(z.files) != keys:
                raise SystemExit("%s: keys differ from %s" % (f.name, files[0].name))
            for k in keys:
                a = z[k]
                if a.dtype != dtypes[k] or a.ndim == 0:
                    raise SystemExit("%s: %s has dtype %s and %d dims (expected %s, >= 1 dim)" % (
                        f.name, k, a.dtype, a.ndim, dtypes[k]))
                cols[k].append(a)
    out_arrays = {"files": np.array([f.name for f in files]), "keys": np.array(keys)}
    for k in keys:
        out_arrays[k] = np.concatenate(cols[k], axis=0)
        out_arrays[k + "__rows"] = np.array([len(a) for a in cols[k]], dtype=np.int64)
    np.savez_compressed(out, **out_arrays)
    print("packed %d files, %d keys -> %s" % (len(files), len(keys), out))


def split(path):
    """(file name, {key: array}) for every original file, in sorted order."""
    with np.load(path, allow_pickle=False) as z:
        names, keys = [str(n) for n in z["files"]], [str(k) for k in z["keys"]]
        parts = {}
        for k in keys:
            rows = z[k + "__rows"]
            if len(rows) != len(names) or rows.sum() != len(z[k]):
                raise SystemExit("%s: row counts of %s do not match" % (path, k))
            parts[k] = np.split(z[k], np.cumsum(rows)[:-1])
    for i, name in enumerate(names):
        yield name, {k: parts[k][i] for k in keys}


def check(src, path):
    files = sorted(Path(src).glob("*.npz"))
    seen = 0
    for (name, arrays), f in zip(split(path), files):
        if name != f.name:
            raise SystemExit("file %d: %s in the pack, %s on disk" % (seen, name, f.name))
        with np.load(f, allow_pickle=False) as z:
            if list(z.files) != list(arrays):
                raise SystemExit("%s: keys differ" % name)
            for k in z.files:
                a, b = z[k], arrays[k]
                if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                    raise SystemExit("%s: %s differs" % (name, k))
        seen += 1
    if seen != len(files) or seen != sum(1 for _ in split(path)):
        raise SystemExit("%d files compared, %d on disk" % (seen, len(files)))
    print("OK: %d files, every array byte-identical (dtype, shape, bytes)" % seen)


def unpack(path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, arrays in split(path):
        np.savez(out / name, **arrays)
        n += 1
    print("unpacked %d files -> %s" % (n, out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pack", "check", "unpack"))
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args(argv)
    {"pack": pack, "check": check, "unpack": unpack}[args.cmd](args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())

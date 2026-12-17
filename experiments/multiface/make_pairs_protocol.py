"""WS3a pair protocol on Multiface: four classes, sampled in a balanced way.

    python3 experiments/multiface/make_pairs_protocol.py            # runs on the frontend too
    python3 experiments/multiface/make_pairs_protocol.py --max-pairs 2000 --seed 1234

Reads `datasets/Multiface/prep/manifest.csv` and writes `experiments/multiface/pairs_protocol.json`.
Stdlib only: no numpy, hence no Slurm job needed.

The four classes
----------------
  a  same subject, same expression, different frames      -> same
  b  same subject, different expression                    -> same
  c  different subjects, same expression                   -> different
  d  different subjects, different expression              -> different

"Expression" is the segment name. The 10 Mugsy v1 subjects have segments `E0xx_*` and the
3 v2 ones have `EXP_*`: the two lists are disjoint, hence class (c) exists only within
v1 or within v2, never across. For the same reason every v1-v2 pair ends up in (d).

The two tests this protocol serves
----------------------------------
  `same_vs_different`  (a)+(b) against (c)+(d): AUC of the metric as an identity
                       discriminator on real scans, without any D_GT.
  `hard_b_vs_c`        (b) against (c): the hard case. In (b) the expression changes but
                       the identity does not; in (c) the expression is the same and the
                       identity changes. A metric that measures the shape of the face instead
                       of the identity ends up below 0.5 exactly here.

Sampling
--------
Cap of `--max-pairs` pairs per class, and within the class round-robin over the natural
groups (subject x segment for (a), subject x pair of segments for (b), pair of
subjects x segment for (c), pair of subjects for (d)): without this, class (c) would
fill up almost only with v1 pairs, which are 45 subject pairs against 3, and (d)
would be dominated by the subjects with more frames.

Classes (a), (b) and (c) are enumerated in full (27k / 286k / 211k pairs, the exact
count is in the json). (d) is not: it has ~3.4 million pairs and materializing them would cost
half a gigabyte to sample 2000 of them. There it is drawn by construction, rejecting pairs with
equal segment and repetitions; the population size is computed by hand.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CLASSES = {
    "a_same_subject_same_expression": "same",
    "b_same_subject_diff_expression": "same",
    "c_diff_subject_same_expression": "different",
    "d_diff_subject_diff_expression": "different",
}

TESTS = {
    "same_vs_different": {
        "positive": ["a_same_subject_same_expression", "b_same_subject_diff_expression"],
        "negative": ["c_diff_subject_same_expression", "d_diff_subject_diff_expression"],
    },
    "hard_b_vs_c": {
        "positive": ["b_same_subject_diff_expression"],
        "negative": ["c_diff_subject_same_expression"],
    },
}

# Number of attempts per drawn pair in class (d) before giving up on the round:
# collisions are very rare (2000 draws out of 3.4e6 pairs), 50 is just a safeguard.
MAX_DRAWS = 50


def read_manifest(path: Path, topology: str = "tracked") -> tuple[dict, dict, dict]:
    """(meshes per (subject, segment), version per subject, segments per subject)."""
    by_cell: dict[tuple[str, str], list[str]] = {}
    version: dict[str, str] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["topology"] != topology:
                continue
            key = (row["subject"], row["segment"])
            by_cell.setdefault(key, []).append(row["name"])
            version[row["subject"]] = row["version"]
    if not by_cell:
        raise RuntimeError(f"no row with topology={topology!r} in {path}")
    for names in by_cell.values():
        names.sort()
    segments: dict[str, list[str]] = {}
    for subject, segment in by_cell:
        segments.setdefault(subject, []).append(segment)
    for seg in segments.values():
        seg.sort()
    return by_cell, version, segments


def repo_relative(path: Path) -> str:
    """Path relative to the repo root when it lies inside it, absolute otherwise."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def ordered(a: str, b: str) -> tuple[str, str]:
    """The metrics are symmetric: a pair is identified by its two sorted names."""
    return (a, b) if a <= b else (b, a)


def balanced_sample(groups: list[list], quota: int, rng: random.Random) -> list:
    """Round-robin over the non-empty groups until the quota is full or the groups run out.

    Each round draws at most one element per group, so small groups empty out and
    large ones carry on: it is the most uniform possible allocation at a fixed quota.
    The order of the groups is reshuffled at every round, otherwise the last round (the one
    truncated by the quota) would always favour the first groups.
    """
    pools = [list(g) for g in groups if g]
    for pool in pools:
        rng.shuffle(pool)
    out: list = []
    while pools and len(out) < quota:
        rng.shuffle(pools)
        survivors = []
        for pool in pools:
            if len(out) < quota:
                out.append(pool.pop())
            if pool:
                survivors.append(pool)
        pools = survivors
    return out


# ------------------------------------------------------------------ the four classes

def groups_a(by_cell: dict) -> list[list[tuple[str, str]]]:
    """Same subject, same segment, different frames. Group = (subject, segment)."""
    return [[ordered(x, y) for x, y in itertools.combinations(names, 2)]
            for _, names in sorted(by_cell.items())]


def groups_b(by_cell: dict, segments: dict) -> list[list[tuple[str, str]]]:
    """Same subject, different segments. Group = (subject, pair of segments)."""
    groups = []
    for subject in sorted(segments):
        for seg_a, seg_b in itertools.combinations(segments[subject], 2):
            groups.append([ordered(x, y)
                           for x in by_cell[(subject, seg_a)]
                           for y in by_cell[(subject, seg_b)]])
    return groups


def groups_c(by_cell: dict, version: dict, segments: dict) -> list[list[tuple[str, str]]]:
    """Different subjects, same segment name. Group = (pair of subjects, segment).

    The segment name coincides only within v1 or within v2, hence pairs across
    the two versions are absent here by construction, not by choice.
    """
    groups = []
    for subject_a, subject_b in itertools.combinations(sorted(segments), 2):
        if version[subject_a] != version[subject_b]:
            continue
        for segment in sorted(set(segments[subject_a]) & set(segments[subject_b])):
            groups.append([ordered(x, y)
                           for x in by_cell[(subject_a, segment)]
                           for y in by_cell[(subject_b, segment)]])
    return groups


def sample_d(by_cell: dict, segments: dict, quota: int, rng: random.Random) -> list[tuple[str, str]]:
    """Different subjects, different segments, by construction. Group = pair of subjects."""
    by_subject = {s: [(seg, name) for seg in segments[s] for name in by_cell[(s, seg)]]
                  for s in sorted(segments)}
    subject_pairs = list(itertools.combinations(sorted(segments), 2))
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    while len(out) < quota:
        rng.shuffle(subject_pairs)
        added = 0
        for subject_a, subject_b in subject_pairs:
            if len(out) >= quota:
                break
            for _ in range(MAX_DRAWS):
                seg_a, name_a = rng.choice(by_subject[subject_a])
                seg_b, name_b = rng.choice(by_subject[subject_b])
                if seg_a == seg_b:
                    continue
                pair = ordered(name_a, name_b)
                if pair in seen:
                    continue
                seen.add(pair)
                out.append(pair)
                added += 1
                break
        if added == 0:  # no productive round: the population is exhausted
            break
    return out


def population_d(by_cell: dict, version: dict, segments: dict) -> int:
    """|d| = (mesh pairs of different subjects) - (those with equal segment), without enumerating."""
    per_subject = {s: sum(len(by_cell[(s, seg)]) for seg in segments[s]) for s in segments}
    total = same_segment = 0
    for subject_a, subject_b in itertools.combinations(sorted(segments), 2):
        total += per_subject[subject_a] * per_subject[subject_b]
        if version[subject_a] != version[subject_b]:
            continue
        for segment in set(segments[subject_a]) & set(segments[subject_b]):
            same_segment += len(by_cell[(subject_a, segment)]) * len(by_cell[(subject_b, segment)])
    return total - same_segment


def version_breakdown(pairs: list[tuple[str, str]], version: dict) -> dict[str, int]:
    """How many sampled pairs lie in v1, in v2, or across."""
    counts = {"v1": 0, "v2": 0, "v1_v2": 0}
    for name_a, name_b in pairs:
        va = version[name_a.split("__")[0]]
        vb = version[name_b.split("__")[0]]
        counts["v1_v2" if va != vb else va] += 1
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", type=Path,
                   default=REPO_ROOT / "datasets/Multiface/prep/manifest.csv")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "pairs_protocol.json")
    p.add_argument("--topology", default="tracked",
                   help="which topology to read from the manifest to list the meshes (the names "
                        "are the same in all three, only the folder changes)")
    p.add_argument("--max-pairs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    by_cell, version, segments = read_manifest(a.manifest, a.topology)
    n_meshes = sum(len(v) for v in by_cell.values())
    print(f"{n_meshes} meshes, {len(segments)} subjects, {len(by_cell)} subject x segment cells")

    rng = random.Random(a.seed)
    enumerated = {
        "a_same_subject_same_expression": groups_a(by_cell),
        "b_same_subject_diff_expression": groups_b(by_cell, segments),
        "c_diff_subject_same_expression": groups_c(by_cell, version, segments),
    }

    classes = {}
    for name, groups in enumerated.items():
        pairs = sorted(set(balanced_sample(groups, a.max_pairs, rng)))
        classes[name] = {
            "label": CLASSES[name],
            "n_groups": len([g for g in groups if g]),
            "n_population": sum(len(g) for g in groups),
            "n_sampled": len(pairs),
            "by_version": version_breakdown(pairs, version),
            "pairs": [list(q) for q in pairs],
        }

    name = "d_diff_subject_diff_expression"
    pairs_d = sorted(set(sample_d(by_cell, segments, a.max_pairs, rng)))
    classes[name] = {
        "label": CLASSES[name],
        "n_groups": len(list(itertools.combinations(sorted(segments), 2))),
        "n_population": population_d(by_cell, version, segments),
        "n_sampled": len(pairs_d),
        "by_version": version_breakdown(pairs_d, version),
        "pairs": [list(q) for q in pairs_d],
    }

    protocol = {
        "protocol": "ws3a_multiface_pairs",
        "seed": a.seed,
        "max_pairs_per_class": a.max_pairs,
        "manifest": repo_relative(a.manifest),
        "topologies": ["tracked", "remesh", "down", "crop", "noisy", "up"],
        "npz_pattern": "datasets/Multiface/prep/{topology}/{name}.npz",
        "operators_pattern": "datasets/Multiface/prep/{topology}_withops[_areanorm]/{name}.npz",
        "n_meshes": n_meshes,
        "n_subjects": len(segments),
        "subjects": {s: {"version": version[s], "n_segments": len(segments[s]),
                         "n_frames": sum(len(by_cell[(s, seg)]) for seg in segments[s])}
                     for s in sorted(segments)},
        "classes": classes,
        "tests": TESTS,
    }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(protocol, fh, indent=1)

    print(f"\nclass                                  groups    population     sampled  v1/v2/mixed")
    for name, info in classes.items():
        v = info["by_version"]
        print(f"  {name:<36} {info['n_groups']:>6} {info['n_population']:>13} "
              f"{info['n_sampled']:>11}  {v['v1']}/{v['v2']}/{v['v1_v2']}")
    for test, spec in TESTS.items():
        pos = sum(classes[c]["n_sampled"] for c in spec["positive"])
        neg = sum(classes[c]["n_sampled"] for c in spec["negative"])
        print(f"  test {test}: {pos} positive vs {neg} negative")
    print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()

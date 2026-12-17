#!/usr/bin/env python3
"""Per-person split of FaMoS, declared BEFORE any use of the data (folder names only).

    python3 experiments/famos/famos_split.py --reg-listing <7z l -slt of the registrations, tsv size\\tpath> \\
        --test-scans external_data/famos/extracted/test_scans/scans --out experiments/famos/split.json

Rule (design notes (not included)):
  - TEST  = the subjects of the TEMPEH test scans (folders ``FaMoS_subject_NNN`` of
    ``test_scans/scans``). If there were more than 20, 20 would be drawn with seed ``--seed``;
    there are 15, hence all of them, without drawing;
  - TRAIN = all other subjects with registrations.
Checks: TEST fully covered by the registrations, TRAIN and TEST disjoint, TRAIN + TEST =
all registered subjects. Standard library only: runs on the frontend too. The file contains only
subject identifiers, no FaMoS data.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

SUBJ_RE = re.compile(r"^FaMoS_subject_\d{3}$")
MAX_TEST = 20


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reg-listing", type=Path, required=True)
    p.add_argument("--test-scans", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    reg = set()
    for line in a.reg_listing.read_text().splitlines():
        parts = line.split("\t")[-1].split("/")
        if len(parts) >= 2 and SUBJ_RE.match(parts[1]):
            reg.add(parts[1])
    test_all = sorted(d.name for d in a.test_scans.iterdir() if d.is_dir() and SUBJ_RE.match(d.name))
    if not reg or not test_all:
        raise SystemExit(f"empty subjects: registrations {len(reg)}, test scans {len(test_all)}")
    missing = sorted(set(test_all) - reg)
    if missing:
        raise SystemExit(f"test subjects without registrations: {missing}")
    if len(test_all) > MAX_TEST:
        test = sorted(random.Random(a.seed).sample(test_all, MAX_TEST))
        rule = f"{MAX_TEST} of {len(test_all)} drawn with random.Random({a.seed}).sample"
    else:
        test = test_all
        rule = f"all {len(test_all)} subjects of the test scans (<= {MAX_TEST}: no drawing)"
    train = sorted(reg - set(test))
    assert not set(train) & set(test), "TRAIN and TEST not disjoint"
    assert set(train) | set(test) == reg, "TRAIN + TEST differs from the registered subjects"
    out = {
        "declared_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "per-person split. TEST = subjects of the TEMPEH test scans (" + rule + "); "
                "TRAIN = all other registered subjects. TEST persons NEVER enter the training data.",
        "n_registered": len(reg), "n_test_scan_subjects": len(test_all),
        "test": test, "train": train,
        "test_scan_subjects_not_in_test": sorted(set(test_all) - set(test)),
        "source": {"reg_listing": str(a.reg_listing), "test_scans": str(a.test_scans)},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[famos-split] registered {len(reg)}, TEST {len(test)} ({test[0]}..{test[-1]}), TRAIN {len(train)} -> {a.out}")


if __name__ == "__main__":
    main()

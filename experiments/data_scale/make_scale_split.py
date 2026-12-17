#!/usr/bin/env python3
"""Explicit split of the large run (and the reduced one of the smoke), from the frozen policy.

    python3 experiments/data_scale/make_scale_split.py            # stdlib only, runs on the frontend

held-out = ``heldout_frozen.json`` (joint_exact policy: EXACTLY the held-out of the joint model
x3dmm_joint_bfm_ict_s1234_1019532); training = all other subjects of BFM (id0000-0499, 392 as
in the joint model), ICT-5000 (id10000-14999) and new ICT (id20000-69999). ``online_eval``: the 16 subjects
of the joint model's online eval (from its run dir), passed explicitly to the trainer, so the
``best_by_*`` are chosen on the same subjects.
Outputs: split_scale.json (large run) and split_smoke.json (40 BFM + 60 ICT-5000 + the 500 new ones
of the first two shards in training; full held-out, the online eval uses 16 of them).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
fz = json.loads((HERE / "heldout_frozen.json").read_text())
held = set(fz["bfm"]) | set(fz["ict_view"]) | set(fz.get("gnm", []))
bfm = [f"id{i:04d}" for i in range(500)]
ict = [f"id{i:05d}" for i in range(10000, 15000)]
new = [f"id{i:05d}" for i in range(20000, 70000)]
train = [s for s in bfm + ict + new if s not in held]
assert not set(train) & held
run_dir = Path(fz["compared_model"]["x3dmm_joint_bfm_ict_s1234_1019532"])
online = json.loads((run_dir / "online_eval_summary.json").read_text())["selected_subjects"]
assert sorted(online) == sorted(fz["online_eval_joint_1019532"]) and set(online) <= held, online
joint_train = set(json.loads((HERE.parents[1] / "experiments/runs/ws2_cross3dmm/splits.json").read_text())
                  ["models"]["joint"]["train"])
assert set(s for s in train if s in set(bfm) | set(ict)) == joint_train, "the old training set is not the joint model's"
heldout = sorted(held, key=lambda s: int(s[2:]))
note = f"policy {fz['policy']}: {fz['reason']}"
(HERE / "split_scale.json").write_text(json.dumps(
    {"source": "experiments/data_scale/heldout_frozen.json", "note": note, "train": train, "heldout": heldout,
     "online_eval": online,
     "counts": {"train_bfm": len(set(train) & set(bfm)),
                "train_ict5000": len(set(train) & set(ict)),
                "train_ict_new": len(set(train) & set(new)),
                "heldout_bfm": len(fz["bfm"]), "heldout_ict": len(fz["ict_view"])}}, indent=0) + "\n")
smoke = ([s for s in bfm if s not in held][:40] + [s for s in ict if s not in held][:60] + new[:500])
(HERE / "split_smoke.json").write_text(json.dumps(
    {"source": "split_scale.json reduced for the smoke", "train": smoke, "heldout": heldout,
     "online_eval": online}, indent=0) + "\n")
print(json.loads((HERE / "split_scale.json").read_text())["counts"], "smoke train", len(smoke),
      "online_eval", online)


# --- 7 October: run with GNM (datasets/GNM_DISTILL, id100000-110099) --------------------------------
import random  # noqa: E402

gnm = [f"id{i}" for i in range(100000, 110100)]
gnm_val = [s for s in gnm if s in held]
assert len(gnm_val) == 100, len(gnm_val)
train_all = [s for s in bfm + ict + new + gnm if s not in held]
# additional online eval on GNM: 16 of the 100 validation ones, declared seed (they do not choose the best_by_*)
gnm_online = sorted(random.Random(20261007).sample(gnm_val, 16))
heldout_all = sorted(held, key=lambda s: int(s[2:]))
(HERE / "split_scale_all.json").write_text(json.dumps(
    {"source": "experiments/data_scale/heldout_frozen.json", "note": note, "train": train_all, "heldout": heldout_all,
     "online_eval": online, "online_eval_extra": {"gnm": gnm_online},
     "counts": {"train_bfm": len(set(train_all) & set(bfm)),
                "train_ict5000": len(set(train_all) & set(ict)),
                "train_ict_new": len(set(train_all) & set(new)),
                "train_gnm": len(set(train_all) & set(gnm)),
                "heldout_bfm": len(fz["bfm"]), "heldout_ict": len(fz["ict_view"]), "heldout_gnm": len(gnm_val)}},
    indent=0) + "\n")
smoke_all = ([s for s in bfm if s not in held][:40] + [s for s in ict if s not in held][:60] + new[:250]
             + [s for s in gnm if s not in held][:250])
(HERE / "split_smoke_all.json").write_text(json.dumps(
    {"source": "split_scale_all.json reduced for the smoke", "train": smoke_all, "heldout": heldout_all,
     "online_eval": online, "online_eval_extra": {"gnm": gnm_online}}, indent=0) + "\n")
print("with GNM:", json.loads((HERE / "split_scale_all.json").read_text())["counts"], "gnm online", gnm_online[:4])

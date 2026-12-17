# Datasheet of the training data of FORMA-Open

Structure after *Datasheets for Datasets* (Gebru et al., Communications of the ACM, 2021). It describes the
synthetic training data of FORMA-Open, which are released as seeds, recipe and code rather than as meshes.

## 1. Motivation

**Purpose.** Train and evaluate learned distances between 3D faces that separate identity from expression and
discretization, and that report size separately from shape. The seeds and recipe let a reader regenerate the
training views from the open generators.

## 2. Composition

**Units.** A view is a triangle mesh of a synthetic identity drawn from a 3D morphable model, with or without an
expression, in one of six discretizations (`original`, `remesh`, `down8k`, `noisy`, `crop`, `up60k`). Six views of
the same identity form a group.

**Sources.** GNM Head, ICT-FaceKit (Light) and FLAME 2023 Open, one third of the groups each. No real person is
captured; no scan enters the training of FORMA-Open.

**Size.** 162,084 groups of six views were written to shards (81,042 shards of two groups, 972,504 views; `training_records/FORMA-Open/producers.json`). The counter `views` of the same file reads 972,510 = 6 x 162,085 because `producer.py` (`worker`) counts views when they are generated and groups when their shard is written: one group was generated when the producers stopped and never written. The trainer used
the views recorded in `training_records/FORMA-Open/views_used.npz` (972,198 rows: domain, label, expression, seed tuple,
view index, noise seed, vertex count, area, size, first use).

**Targets.** `v3_work/stream/targets.py` computes, from the neutral shape of each identity, the form reference (FR,
metric) and the shape reference (SR, size-free), on the common face region of the unified reference space, and the
size `S`.

**Splits.** Training identities are drawn from the generators with fresh seeds; the held-out identities used for
monitoring and for the calibration of `c` use a reserved seed (`experiments/massive/heldout.py`). The evaluation
sets of the paper use other models (FaceScape, HIFI3D, FaceVerse) and real scans (FaMoS, Ava-256), listed in
`README.md`.

**Completeness.** The training shards are not kept. The logs record the seed of every view used; the recipe (views
per group, expression share, discretization weights, operators) is given by the flags of the run
(`training_records/FORMA-Open/launch.txt`, `producers.json`) and by the code. The logs do not record the online
augmentations of the trainer (noise, rigid perturbations), which are drawn from the seed of the run.

**Representativeness.** The data are samples of parametric models, not a representative sample of the human
population. No demographic attribute is inferred or recorded.

**Personal data.** None in the training data of FORMA-Open. The repository also includes, for the evaluation, the
subject identifiers of the FaMoS, Ava-256 and Multiface splits, not their data.

## 3. Generation

`v3_work/stream/producer.py` draws, for each group, the identity, the expressions, the discretizations and the noise
seeds from `SeedSequence([seed, worker, group])`; `v3_work/stream/views.py` builds the meshes and the operators;
`v3_work/stream/regen.py` repeats the draws of a group from its seed tuple. The run used 18 producer processes on one
node, with 3 GPUs for training (`README.md`, "Reproducing the models").

## 4. Preprocessing

`v3_work/stream/views.py` applies the six discretizations (some routines come from
`v2_work/genict/make_ict_topologies.py`). `v3_work/stream/sources.py`, `v3_work/unified_gt/` and
`v3_work/canonical_gt/` provide the canonical frames, the common region and the targets; `v3_work/stream/consumer.py`
serves each view in the global input frame and adds the online perturbations. The `face` region of FLAME 2023 comes
from `FLAME_masks.pkl`, a separate file whose terms are not declared.

## 5. Uses

**Intended use.** Research on the geometric comparison of 3D faces, robustness to expressions and discretizations, and
reproduction of the benchmark.

**FORMA-Open.** Identities and training meshes come only from GNM Head, ICT-FaceKit and FLAME 2023 Open; the target
metric is defined on a reference space built from several templates, including non-open sources. The weights are
not included in this release; their redistribution is under license review.

**Not intended.** Identification of persons, decisions about people, medicine, surveillance or demographic
classification. Invariance on synthetic data does not establish anonymity, fairness or validity on real scans.

## 6. Distribution

This repository: seeds, records and code (licenses in `LICENSES.md`). Each source keeps its own license
(`release/LICENSE_MATRIX.md`); derivatives of different sources carry all their attributions.

## 7. Maintenance

The data, code and documentation are versioned together, and the weights will be once published; corrections come as new versions with a list of changes.

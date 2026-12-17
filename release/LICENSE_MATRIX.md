# License matrix and provenance

Licenses of the sources used by the work, what this repository contains from each of them, and the attributions that
apply. "Not verified" marks a point that depends on the exact package downloaded and that was not checked against it;
it does not mean permission. This matrix does not replace any license text. No URLs are given: each source is named
with its official distributor, and the references are in the paper.

## Sources

| Source | License | In this repository | Attributions and conditions |
|---|---|---|---|
| GNM Head | Apache-2.0 (LICENSE of the official GNM Head repository, Ploumpis et al., 2026; the model README declares the same license) | no model file; seeds of the FORMA-Open training views; the FORMA-Open and FORMA-DGCNN-Open weights (not included: license review pending) | Apache text, NOTICE file if supplied, indication of modifications, citation of the model |
| ICT-FaceKit Light | MIT (LICENSE of the official ICT-FaceKit repository, Li et al., CVPR 2020) | no model file; seeds of the FORMA-Open training views; the FORMA-Open and FORMA-DGCNN-Open weights (not included: license review pending) | copyright notice and MIT text |
| FLAME 2023 Open | CC BY 4.0 with the additional terms of the Open model on the official FLAME license page (Li et al., SIGGRAPH Asia 2017) | no model file; seeds of the FORMA-Open training views; the FORMA-Open and FORMA-DGCNN-Open weights (not included: license review pending) | credit, license, modifications, reference to FLAME and its additional terms |
| BFM 2009 | non-commercial license agreement (official Basel Face Model 2009 release; Paysan et al., AVSS 2009) | no mesh or model; identifiers of the 500 BFM 2009 training identities of FORMA-Compact in the training splits (`experiments/data_scale/`, `experiments/runs/evidence/trainer_v3/ablations/c3f/`) | citation and agreement conditions |
| BFM 2019 | non-commercial agreement with restrictions on derivatives (official BFM 2019 website, Gerig et al., FG 2018) | no mesh or model; a training source of FORMA-Full only (weights not included) | citation and agreement conditions |
| FaceScape bilinear v1.6 | FaceScape license agreement, non-commercial, no distribution (Yang et al., CVPR 2020; Zhu et al., TPAMI 2023) | no mesh or model; identifiers of the synthetic evaluation identities | citation and agreement conditions |
| HIFI3D | research use under the terms of the model; the code license is separate from that of `AI-NEXT-Shape.mat` (Bao et al., ACM TOG 2022) | no mesh or model; identifiers of the synthetic evaluation identities | citation and model notices |
| FaceVerse v2 | code BSD-2-Clause; no license declared for the model (Wang et al., CVPR 2022) | no mesh or model; identifiers of the synthetic evaluation identities | citation; model terms not declared |
| FaMoS | individual non-commercial license, no redistribution (TEMPEH / FaMoS portal, Bolkart et al., CVPR 2023) | the subject identifiers of the split (`experiments/famos/split.json`); no scans, registrations or references. The scans are requested from the official distributor | MPI citation and license terms |
| NoW | non-commercial license (RingNet / NoW, Sanyal et al., CVPR 2019) | no images, scans, landmarks or references; evaluation code only | citation and benchmark conditions |
| Ava-256 | CC BY-NC 4.0 (official Ava-256 repository, Martinez et al., NeurIPS Datasets and Benchmarks 2024) | the subject identifiers of the split (`experiments/ava256/split.json`); no captures or references | credit, CC BY-NC terms, modifications |
| Multiface | CC BY-NC 4.0 | the subject identifiers and sampled pairs of the pair protocol (`experiments/multiface/pairs_protocol.json`); no captures | credit, CC BY-NC terms |
| FLAME 2020 | non-commercial, no distribution without permission (official FLAME license page) | nothing. It is a dependency of the reconstruction of the reference space of the targets (common face region and maps between templates); it is not needed to train or evaluate with the space already built and is not a training source of any model | citation and license terms |

## Derivatives, per source

`A`, `M`, `F` are the licenses that would apply to a derivative of a single open source: `A` = Apache-2.0 with its
notices, `M` = MIT with its notices, `F` = CC BY 4.0 with the FLAME terms. `R` = the specific license of the source.
`V` = not verified; not distributed.

| Origin | Neutral meshes | Discretization variants | Views with expressions | FR/SR references | Learned weights | Maps between templates | Masks and regions |
|---|---|---|---|---|---|---|---|
| GNM | A | A | A | V (reference space not open) | FORMA-Open and FORMA-DGCNN-Open (seed 1234): not included (license review pending) | V | A for native regions |
| ICT | M | M | M | V (reference space not open) | FORMA-Open and FORMA-DGCNN-Open (seed 1234): not included (license review pending) | V | M for the region of the package |
| FLAME 2023 Open | F | F | F | V (reference space not open) | FORMA-Open and FORMA-DGCNN-Open (seed 1234): not included (license review pending) | V | V for `FLAME_masks.pkl` (terms not declared) |
| BFM 2009 | R, no | R, no | R, no | V, no | not included (FORMA-Compact) | R/V, no | R/V, no |
| BFM 2019 | R, no | R, no | R, no | V, no | not included (FORMA-Full) | R/V, no | R/V, no |
| FaceScape | R, no | R, no | R, no | V, no | not included | R/V, no | R/V, no |
| HIFI3D | R, no | R, no | R, no | V, no | not included | R/V, no | R, no |
| FaceVerse | R, no | R, no | R, no | V, no | not included | R/V, no | R/V, no |
| FaMoS | R, no | R, no | R, no | R/V, no | not included | R/V, no | R/V, no |
| NoW | R, no | R, no | R, no | R/V, no | none | R/V, no | R/V, no |
| Ava-256 | R, no | R, no | R, no | V, no | none | V, no | V, no |
| FLAME 2020 | R, no | R, no | R, no | V, no | none | V, no | R/V, no |

Each cell carries the attributions of its row in the first table, plus those of any other asset used by the
transformation.

## Shared artifacts

| Artifact | Origin | In this repository | Notes |
|---|---|---|---|
| Hybrids, transferred expressions, cross-template views | all identity, expression, template, mask and map sources involved | not used by FORMA-Open | `v3_work/stream/producer.py`, `v3_work/stream/sources.py` (`inherited_license`), `v3_work/stream/xtemplate.py` record every source of a view |
| FLAME 2023 `face` region (`FLAME_masks.pkl`) | separate file, terms not declared | not included | it defines the topology of every FLAME 2023 view (`v3_work/unified_gt/flame_region.py`, `v3_work/mm/loaders.py`) |
| Reference space: averages, area weights, barycentric maps, common region of 1,478 points | templates of FLAME 2020, BFM 2009 (REMESH meshes), ICT, GNM, FaceScape, HIFI3D, FaceVerse and Multiface | not included; rebuilt by `v3_work/unified_gt/`, which needs FLAME 2020 for the common region and the maps | `v3_work/unified_gt/domains.py`, `v3_work/unified_gt/unified.py`, `v3_work/canonical_gt/cgt.py`, `v3_work/stream/targets.py` |
| FR/SR references and calibration constants | meshes plus the reference space | aggregated results and the calibration constants only | `v3_work/stream/targets.py`, `v3_work/canonical_gt/train_fr_sr.py` |
| Subject splits and pair lists | identifiers of the original datasets | included | they select subjects of the official releases; the data stay under their licenses |
| FORMA-Open weights | identities and training meshes only from GNM Head, ICT-FaceKit and FLAME 2023 Open; the target metric is defined on the reference space above, which includes non-open sources | not included (license review pending) | EMA weights of epoch 230, never a checkpoint selected on validation; data paths removed from the arguments (`weights/FORMA-Open/README.md`) |
| FORMA-DGCNN-Open weights (seed 1234) | the same training sources and target as FORMA-Open, with a DGCNN encoder | not included (license review pending) | EMA weights of epoch 230, the checkpoint of every FORMA-DGCNN-Open row of the paper, never a checkpoint selected on validation; data paths removed from the arguments (`weights/FORMA-DGCNN-Open/README.md`) |
| FORMA-Compact and FORMA-Full weights | trained also on BFM 2009 (Compact) or on BFM 2019, FaMoS and other non-open generators (Full) | not included | |
| Recipes, seeds and checksums of FORMA-Open | own records of the run | included (`training_records/FORMA-Open/`) | seeds select draws of the open generators |
| Human study | stimuli and responses | analysis code and aggregated results only | no responses or stimuli are included |

The legal notices of third-party sources are kept.

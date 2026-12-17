# Regenerating data, seeds and views under your own licence

This guide explains how to obtain the third-party assets and how the included code regenerates the training views,
the evaluation identities and the references. It provides no restricted model or scan. Placeholders in angle
brackets must be replaced with local paths, after acquiring the necessary rights.

The following checks were run on an earlier internal build that also included the two Open checkpoints (not
included in this public release, pending license review): the FORMA-Open and FORMA-DGCNN-Open examples on GNM Head
meshes (`tools/forma_open_example.py`, outputs in `README.md`); the table generators on the included results;
`sha256sum -c SHA256SUMS`; the loading of the FORMA-Open and FORMA-DGCNN-Open weights, whose tensors are identical to those
of the training checkpoints; the lossless unpacking of `training_records/FORMA-Open/views_used.npz` against the 690 original logs.
The regeneration of three logged FORMA-Open groups (18 views, one group per generator) from their seeds with
`training_records/FORMA-Open/recipe.json` and `--views-only`, following Sec. 3: label, expression, vertex count and area
equal the logged values. Not run
for this repository: the download of the assets, the regeneration of the whole training set, the training, the
recomputation of the references and the evaluation on licensed data.

## 1. Assets to obtain from their distributors

No URLs are given: each resource is named with its official distributor, and the references are in the paper.

| Source | Files required by the code | Distributor, license and configuration |
|---|---|---|
| GNM Head | `gnm_head.npz` | Official GNM Head release (Ploumpis et al., 2026), Apache-2.0. `FORMA_MM_GNM`. |
| ICT-FaceKit | directory `FaceXModel` (Light), geometries and `vertex_indices.json` | Official ICT-FaceKit repository (Li et al., CVPR 2020), MIT. `FORMA_MM_ICT`. |
| FLAME 2023 Open | `flame2023_Open.pkl` (not the standard model); `FLAME_masks.pkl` for the `face` region | Official FLAME website (Li et al., SIGGRAPH Asia 2017), CC BY 4.0 with the terms of the Open model; the mask file has its own terms. `FORMA_MM_FLAME2023`, `FORMA_MM_FLAME_MASKS`. |
| BFM 2009 | the 500 meshes `id*_GTready_original.npz` of `datasets/REMESH` (REMESH meshes on the BFM 2009 topology, crop p23470: 23,470 of the 53,215 vertices of the 3DDFA topology), used by FORMA-Compact | Official Basel Face Model 2009 release, non-commercial license. Their model coefficients and the generator that drew them are not available. `v3_work/unified_gt/domains.py` reads them. |
| BFM 2019 | `model2019_bfm.h5`, converted to `model2019_bfm.npz` with `v3_work/mm/bfm2019_convert.py`, used by FORMA-Full | Official BFM 2019 website (Gerig et al., FG 2018), non-commercial agreement. `FORMA_MM_BFM2019`. The conversion does not make the model redistributable. |
| FaceScape | `facescape_bm_v1.6_847_300_52_id.npz` | Official FaceScape release of the bilinear model (Yang et al., CVPR 2020; Zhu et al., TPAMI 2023), license agreement. `FORMA_MM_FACESCAPE`. |
| HIFI3D | `AI-NEXT-Shape.mat` (the exact model used) | Official HIFI3D repository (Bao et al., ACM TOG 2022), research use under the model terms. `FORMA_MM_HIFI3D`; `--model-file` for `experiments/zs3dmm/zs_identities.py`. |
| FaceVerse | `faceverse_simple_v2.npy` | Official FaceVerse repository (Wang et al., CVPR 2022); code BSD-2-Clause, no license declared for the model. `FORMA_MM_FACEVERSE`; `--model-file` for the zero-shot script. |
| FaMoS | registrations and test scans of the TEMPEH package; the code expects `registrations/registrations/` and `test_scans/scans/` under the local root (`experiments/famos/famos_common.py`) | Official TEMPEH / FaMoS portal (Bolkart et al., CVPR 2023), individual non-commercial license. The archive includes the subject identifiers of the split (`experiments/famos/split.json`), not the scans: request the scans from the official distributor. |
| NoW | images, landmarks, validation scans in the official layout; the test scans are held by the benchmark | Official NoW portal (Sanyal et al., CVPR 2019), non-commercial license, and the official NoW evaluation code. `FORMA_NOW_DIR`, `FORMA_NOW_RECON`, `FORMA_NOW_WORK`, `FORMA_NOW_OUT`. |
| Ava-256 | metadata including `256_ids.csv`, frame lists and `kinematic_tracking/registration_vertices.zip` for the captures of the protocol | Official Ava-256 repository (Martinez et al., NeurIPS Datasets and Benchmarks 2024), CC BY-NC 4.0. `experiments/ava256/ava_download.py` follows the layout of the official download. The archive includes the subject identifiers of the split (`experiments/ava256/split.json`), not the captures. |
| FLAME 2020 | `generic_model.pkl` | Official FLAME website, non-commercial, no distribution. A dependency of the reconstruction of the reference space of the targets (common face region and maps between templates, `v3_work/unified_gt/pipeline.sbatch`). Not needed to train or evaluate with the space already built, and not a training source of any model. |

Scientific dependencies: Python 3.10, PyTorch 2.5, NumPy, SciPy, libigl, potpourri3d, robust-laplacian (versions in
`README.md`).

## 2. The reference space

`sources.Unified` loads the unified reference space and `CanonTargets` the canonical frames and targets. Setting the
paths of the model files is not enough: the maps of the unified space, the common face region, the area weights and
the calibrations are rebuilt with `v3_work/unified_gt/pipeline.sbatch` from the source models, including non-open
ones (FLAME 2020 for the common region and the maps). They are not included, for that reason.

FORMA-Open was trained only on identities and meshes of GNM Head, ICT-FaceKit and FLAME 2023 Open; its target is
defined on the reference space above, built from several templates including non-open sources (BFM, FLAME 2020,
FaceScape, HIFI3D, FaceVerse, Multiface). The data inputs of the run that are not open (size table, scale table,
`dist_npz`, `data_dir`) do not enter the weights. The weights (and those of FORMA-DGCNN-Open, same sources and target) are not included in this
release, pending license review (`weights/FORMA-Open/README.md`, `weights/FORMA-DGCNN-Open/README.md`).

FaMoS views are built on FLAME 2023 by `sources.build_sources(release=True)`; the preprocessing of FaMoS
(`experiments/famos/famos_subsample.py`) and of Ava-256 (`experiments/ava256/ava_corr.py`, `ava_gt.py`,
`ava_views.py`) uses the same reference space.

The launchers contain placeholders for the paths and the cluster settings; set them for your own system. The
scripts write their outputs next to the repository, under `datasets/` and `experiments/runs/`.

## 3. Stream: seeds, provenance and replay

| Component | What it records or uses |
|---|---|
| `v3_work/stream/producer.py` | CPU seed `[seed, worker, group]`, one generator per group; `view_recipe` fixes the order of the draws (identity, expression, label, noise seed) |
| `v3_work/stream/producer.py` (`recipe`), `v3_work/stream/ring.py` | the recipe in the JSON header of each shard; per group the seed, sources, license and origin; per view `vi`, `noise_seed`, `frame` and optional `partial` |
| `v3_work/stream/gpu_producer.py` | group seed with the identifier of the GPU producer; per view the pool seed |
| `v3_work/stream/xtemplate.py` | arrival template of cross-template views, with the configuration and a checksum of the maps |
| `v3_work/stream/consumer.py`, `v3_work/stream/views_log.py` | the logs `views_used/rank*_e*.npz`: categorical columns with their vocabularies, group seeds, `vi`, label, expression and noise seed of every view the trainer used |
| `v3_work/stream/regen.py` | repeats the draws from a seed tuple and a recipe; `--shard` also checks the geometry against a shard |

To regenerate a view, `--seed` must be the tuple recorded for its group (`seed0, seed1, seed2` in
`training_records/FORMA-Open/views_used.npz`), not the default of the producer. The training shards of FORMA-Open are
not kept, and no command writes the recipe on its own: the producers write it in the header of every shard
(`producer.recipe`). `training_records/FORMA-Open/recipe.json` is that recipe rebuilt from the flags of the run
(`training_records/FORMA-Open/launch.txt`, `producers.json`, and the defaults of `v3_work/stream/producer.py` and
`v3_work/stream/views.py`: 6 views per group, expression probability 0.6 with a share of 0.5 per group, the six
discretizations drawn as a permutation, working topology of at most 12,000 vertices, no augmentation, no partial
views, no cross-template views). It was checked by regenerating three logged groups, one per generator (18 views):
label, expression, vertex count and area in mm^2 equal the logged values for every view.

By default `regen.py` also recomputes the targets of each view, which need the unified reference space (Sec. 2,
not included). `--views-only` regenerates only the geometry of the views, without that space: the canonical
similarity of each generator is read from `release/regen/canonical_transforms_open.json` (GNM Head, ICT-FaceKit,
FLAME 2023 Open; `FORMA_MM_CANONICAL_JSON`) and the millimeter factor from
`experiments/runs/evidence/e12/frames.json`. Without the canonical file the views come out in another frame.
FLAME 2023 Open also needs the `face` mask (`FORMA_MM_FLAME_MASKS`) and a landmark file that is not included:
`assets/utils/FLAME-face.json` under the root of the repository (the path read by `v3_work/mm/loaders.py`), a JSON with
`Npoints` (1787, the vertices of the `face` region) and `lmk_indices` (the 51 iBUG landmarks 17-67 as indices into
that region). It is derived from the FLAME assets and no included script writes it. GNM Head and ICT-FaceKit views
do not need it.

```bash
# From the root of the repository.
export FORMA_MM_GNM="<licensed-data>/gnm_head.npz"
export FORMA_MM_ICT="<licensed-data>/FaceXModel"
export FORMA_MM_FLAME2023="<licensed-data>/flame2023_Open.pkl"
export FORMA_MM_FLAME_MASKS="<licensed-data>/FLAME_masks.pkl"
export FORMA_MM_CANONICAL_JSON=release/regen/canonical_transforms_open.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# One view group from its seed tuple and the recipe of the run (geometry only).
python3 v3_work/stream/regen.py --views-only --domain "<domain>" \
  --seed "<seed0,seed1,seed2>" --recipe training_records/FORMA-Open/recipe.json --out "<local-output>"

# Replay and check against a shard, if you hold one.
python3 v3_work/stream/regen.py --shard "<shard>" --group "<group-index>"
```

The seed tuple of a group is `seed0, seed1, seed2` = base seed of the run, producer process, group index within the
process. To list the tuples available for each generator, unpack the log and read it with `v3_work/stream/views_log.py`
(from the root of the repository, inside the environment):

```bash
python3 tools/pack_views.py unpack training_records/FORMA-Open/views_used.npz "<local-output>/run/views_used"
python3 -c "
import sys; from pathlib import Path; sys.path.insert(0, 'v3_work/stream'); import views_log
t = views_log.load(Path(sys.argv[1]))
g = sorted({(str(d), int(a), int(b), int(c)) for d, a, b, c in zip(t['domain'], t['seed0'], t['seed1'], t['seed2'])})
for dom in sorted({x[0] for x in g}):
    s = [x for x in g if x[0] == dom]
    print(dom, len(s), 'groups, e.g.', ' '.join('%d,%d,%d' % x[1:] for x in s[:3]))
" "<local-output>/run"
```

```text
unpacked 690 files -> <local-output>/run/views_used
flame2023 53981 groups, e.g. 20261009,0,3 20261009,0,8 20261009,0,17
gnm 54026 groups, e.g. 20261009,0,0 20261009,0,1 20261009,0,2
ict 54026 groups, e.g. 20261009,0,4 20261009,0,6 20261009,0,9
```

A complete example on the first GNM tuple, with the variables of the block above exported:

```bash
python3 v3_work/stream/regen.py --views-only --domain gnm --seed 20261009,0,0 \
  --recipe training_records/FORMA-Open/recipe.json --out "<local-output>/regen"
```

It prints `[regen] gnm [20261009, 0, 0]: 6 views remesh/expr, noisy/neutral, down8k/neutral, original/neutral,
up60k/expr, crop/expr` and writes `gnm_20261009-0-0_v0.npz` to `gnm_20261009-0-0_v5.npz` (keys `V`, `F`, `label`,
`expr`, `mm_factor`; `V` times `mm_factor` is in mm) and the provenance json.

The `--domain/--seed/--recipe` form does not pass the GPU pool seeds to `regenerate`, so views of the GPU producer
with pool variants are checked with `--shard` but not exported by that command (FORMA-Open used only CPU producers).
Spectral operators are not reproduced bit for bit (eigensolver). The meshes are reproduced in the same software
environment with one BLAS thread, as above; `up60k` is the exception to watch: with more BLAS threads the 3DMM sum
changes in the last bit and the decimation of the subdivided mesh can take another path, so `up60k` meshes are
guaranteed only with one thread. A recompressed NPZ can differ in bytes for the same content.

## 4. Offline generators and external benchmarks

HIFI3D and FaceVerse evaluation identities: `experiments/zs3dmm/zs_identities.py` reads `--model-file`, draws weights
with an explicit generator and writes `identity_weights.json` and `manifest.json` (seed, sigma, truncation, hash of the
model). To reproduce the benchmark use the registered parameters; the seeds of the evaluation draws are in the
docstring of `experiments/full_matrix/fm_eval.py`.

```bash
python3 experiments/zs3dmm/zs_identities.py --domain hifi \
  --model-file "<licensed-data>/AI-NEXT-Shape.mat" --seed "<registered-seed>" \
  --n-identities "<registered-count>" --sigma "<sigma>" --trunc "<trunc>" \
  --out-dir "<local-output>/identities"
# FaceVerse: --domain fv and the FaceVerse model file.
python3 experiments/zs3dmm/make_zs_topologies.py --prefix hifi \
  --in-dir "<local-output>/identities" --out-dir "<local-output>/topologies" --n-cores 1
# FaceVerse: --prefix fv.

python3 experiments/zs3dmm/dev_fs_identities.py --model facescape --seed "<registered-seed>" \
  --n-identities "<registered-count>" --out-dir "<local-output>/facescape"
python3 experiments/zs3dmm/make_zs_topologies.py --prefix fs \
  --in-dir "<local-output>/facescape" --out-dir "<local-output>/facescape-topologies" --n-cores 1
```

These offline generators are separate from the stream: the number of earlier draws and the order of the weights
matter, so their seeds cannot be exchanged with those of `regen.py`. Expressions use
`experiments/zs3dmm/make_zs_expr_topologies.py` and `experiments/zs3dmm/dev_fs_expr_topologies.py`.

**FaMoS.** Obtain the licensed package and keep its structure. The split is `experiments/famos/split.json` (generator
`experiments/famos/famos_split.py`); frame selection and neutral estimation are in
`experiments/famos/famos_subsample.py`.

**NoW.** Provide your own reconstructions in the official layout and evaluate them with the official NoW evaluation
code of the benchmark (not included; its metrical variant gives the metric reading).
The hidden test scans are evaluated by the benchmark service.

**Ava-256.** `experiments/ava256/ava_download.py --ids "<metadata>/256_ids.csv" --out "<local-raw>" --size "<version>"
--eye-neutral "<quota>" --workers 1` downloads the captures of the protocol from the official release; set `FORMA_AVA256_BASE_URL` to the base URL of
the release, obtained from the official distributor of Ava-256.
`experiments/ava256/ava_views.py identities` and `ava_views.py view` build the evaluation views, after the
correspondences and references of the protocol (`experiments/ava256/PROTOCOL_CONFIRMATORY_candidate.md`).

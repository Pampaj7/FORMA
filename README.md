<h1 align="center">FORMA</h1>

<h3 align="center">Form, Shape, Alignment: What Should 3D Face Distances Preserve?</h3>

<p align="center">
Leonardo Pampaloni<sup>1</sup> · Claudio Ferrari<sup>2</sup> · Federico Nocentini<sup>3</sup> · Andrea Cavallaro<sup>4</sup> · Birkan Tunc<sup>5</sup> · Stefano Berretti<sup>2</sup> · Andreas Møgelmose<sup>1</sup>
<br>
<sup>1</sup>Aalborg University · <sup>2</sup>University of Florence · <sup>3</sup>Trinity College Dublin · <sup>4</sup>EPFL · <sup>5</sup>Children's Hospital of Philadelphia
</p>

<p align="center">
<img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg" alt="arXiv: coming soon">
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="Code: MIT"></a>
<a href="LICENSES.md"><img src="https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg" alt="Results: CC BY 4.0"></a>
<img src="https://img.shields.io/badge/python-3.10-3776AB.svg" alt="Python 3.10">
</p>

<p align="center">
<img src="docs/figures/teaser.png" width="620" alt="Pairwise registration, 3DMM fitting and FORMA compared">
</p>
<p align="center"><sub><b>Encode once, compare form and shape.</b> Pairwise registration aligns each mesh pair, while 3DMM
fitting optimizes a model for each mesh. FORMA encodes each mesh once and compares either form (size kept) or shape
(size removed). Times: all pairs of 10,000 meshes on one V100 node (rigid ICP projected); ρ: Spearman correlation with
the form reference. For rigid ICP and the fits, ρ is the value obtained after applying the size-and-shape
composition.</sub></p>

> **Alignment is not a preprocessing step: it is the definition of what is being measured.**

## The idea

Two faces can differ in size, in proportions, or in both. Meshes from different scanners and models do not share a
topology, so most methods align two surfaces before comparing them, and that alignment silently decides which
differences survive: rigid alignment keeps size, per-pair scaling or size normalization removes it. We make the choice
explicit with two geometric references that need no pairwise registration:

- **Form (FR)** preserves physical size, in millimeters;
- **Shape (SR)** removes it.

Neither is right in general. In our experiments, form helps to recognize the same person across real scans, while
shape agrees better with human judgments of resemblance.

## Highlights

- **Alignment decides what a distance measures.** On unseen real subjects, removing size lowers agreement with the
  form reference.
- **Size helps recognition; resemblance follows shape.** Retaining size can improve identity verification, whereas
  human resemblance judgments rely primarily on shape.
- **A recipe that needs no training.** Building on Kendall's size-and-shape decomposition, a size estimate per face and
  a shape distance per pair combine into a form distance in millimeters. It improves rigid ICP and morphable-model fits
  in 14 of 15 settings.
- **Encode once.** FORMA distills this formulation into a single forward pass per mesh. Its fastest variant compares
  all pairs of 10,000 meshes in about a minute, with an error similar to that of morphable-model fits, which take at
  least ten times longer, while rigid ICP takes days.

## Removing size changes which face is closer

<p align="center">
<img src="docs/figures/alignment.png" width="620" alt="Per-vertex distances under three alignments">
</p>
<p align="center"><sub><b>A</b> has the shape of <b>R</b> but is larger; <b>B</b> has its size but different
proportions. Colors: per-vertex distance to <b>R</b>. Rigid alignment (P1, as in the form reference, FR) keeps the size
difference and finds <b>B</b> closer; per-pair scale (P2) and size normalization with non-rigid registration (P3) remove
it, as the shape reference (SR) does, and find <b>A</b> closer, as did 75% of the participants who rated this
pair.</sub></p>

## What additional alignment removes

<p align="center">
<img src="docs/figures/alignment_ladder.png" width="620" alt="Loss of agreement with FR at each alignment step">
</p>
<p align="center"><sub>Loss of Spearman agreement with FR at each step, with 95% confidence intervals. Step 2 compares
rigid ICP with pairwise non-rigid ICP on size-normalized meshes. Open marker: unresolved on Ava-256 because more than 5%
of registrations fail.</sub></p>

## Agreement versus cost

<p align="center">
<img src="docs/figures/agreement_vs_cost.png" width="480" alt="Spearman agreement with FR and SR against computation time">
</p>
<p align="center"><sub>Agreement on Ava-256: Spearman with FR (top) and SR (bottom) against the time for all pairs of
10,000 meshes on one V100 node; pairwise and rendered-feature times projected. Marker details are in the paper.</sub></p>

## Getting started

- **Reproduce the tables of the paper** from the aggregated results, with the Python standard library only:
  `python3 figures/scripts/paper_tables.py`. Every command, with its inputs, is listed in
  [Reproducing the tables and figures](#reproducing-the-tables-and-figures).
- **Set up the environment** for the rest of the code: [Installation and example](#installation-and-example).
- **Obtain the data** from their providers: [Data](#data). No mesh or scan of real people, no third-party 3D
  morphable model and no ground-truth matrix is included; they are recomputed with the code.
- **Weights.** The FORMA-Open and FORMA-DGCNN-Open checkpoints are documented in [`weights/`](weights/) and will be
  published after license review; the usage example `tools/forma_open_example.py` is ready for them. The FORMA-Compact
  and FORMA-Full weights will not be released, because they were trained on non-open sources.

## Citation

```bibtex
@article{pampaloni2026forma,
  title   = {Form, Shape, Alignment: What Should 3D Face Distances Preserve?},
  author  = {Pampaloni, Leonardo and Ferrari, Claudio and Nocentini, Federico and Cavallaro, Andrea and Tunc, Birkan and Berretti, Stefano and M{\o}gelmose, Andreas},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

# Reproducibility guide

This repository holds the code of the benchmark and of FORMA, the pre-registered protocols, the aggregated results
behind the tables and figures, the subject splits and the training records of FORMA-Open. Some identifiers and data
names in the code are in Italian; [`docs/GLOSSARY.md`](docs/GLOSSARY.md) gives their meaning.

## Contents

```text
FORMA/
├── README.md, LICENSES.md, PROTOCOLS.md (protocols with their SHA-256; frozen code of the Ava-256 test), SHA256SUMS
├── weights/FORMA-Open/, weights/FORMA-DGCNN-Open/   config.json (hyperparameters) and README; checkpoints pending license review
├── tools/                     environment setup, usage example of FORMA-Open (forma_open_example.py), view-log packing
├── v3_work/                   FORMA: encoder and training (trainer/, stream/), references (unified_gt/, canonical_gt/),
│                              3D morphable-model loaders and augmentations (mm/, mm_aug/)
├── experiments/               evaluation code of every table; experiments/runs/evidence/ holds the aggregated results
│                              (posthoc/ one folder per post hoc analysis, posthoc/supp_fill/ the cells added last)
├── figures/scripts/           table generator paper_tables.py and figure scripts; figures/scripts_author/ the scripts,
│                              input tables and drawn values (*.values.csv) of three figures
├── additional_results/        tables not shown in the paper, with their sources ("Additional results")
├── training_records/FORMA-Open/  command line, arguments, producer configuration and the seed of every training view
├── release/                   where to obtain each dataset and how to regenerate data and views; license matrix; datasheet
├── face_embedding/, v2_work/, faceBench/   earlier modules imported by the code above
└── diffusion-net/             DiffusionNet (third party, MIT)
```

## Installation and example

Environment: the NGC PyTorch 24.10 container (public image `nvcr.io/nvidia/pytorch:24.10-py3`: Python 3.10,
PyTorch 2.5, NumPy 1.24, SciPy 1.14) with a virtual environment that adds libigl 2.6.3, potpourri3d 1.4.0 and
robust-laplacian 1.1.0. Shell scripts are run with `bash <script>`.
`tools/setup_env.sh` creates the environment; run it on the host, not inside the container, because it
calls `singularity exec` itself. pip needs network access.

```bash
CONTAINER=/path/to/pytorch_24.10.sif VENV=/path/to/venv bash tools/setup_env.sh
```

Already inside the container (for example in a `singularity shell` or `docker run` of the same image), the same
three steps by hand:

```bash
python3 -m venv --system-site-packages --without-pip /path/to/venv
source /path/to/venv/bin/activate
python3 -m pip install libigl==2.6.3 potpourri3d==1.4.0 robust-laplacian==1.1.0
```

`experiments/env.sh` and `experiments/run.sh` run the code inside the container with the venv active: export
`CONTAINER` (the `.sif` image; `<local-path>` in `env.sh` is a placeholder) and `VENV` before using them. DiffusionNet
is included in `diffusion-net/` and found by the code. A GPU is not needed for the example. Run the Python commands of
this README as written (`python3 <script>`): `python3 -I` drops the script directory from `sys.path`, and the scripts
that import sibling modules (for example `experiments/mm_agreement/ma_dae.py`, which imports `ma`) then fail.

When the weights are published (`weights/`, pending license review), load FORMA-Open and compare GNM Head meshes. The only asset needed is `gnm_head.npz` from the official GNM Head
release (Apache-2.0). From the root of the repository, inside the environment:

```bash
export FORMA_MM_GNM=/path/to/gnm_head.npz
python3 tools/forma_open_example.py --seed 0
```

The example draws two GNM identities, builds three views with the producer code (A: identity 1, original mesh;
B: identity 1, remeshed; C: identity 2, original mesh), serves them with the input frame of the checkpoint, embeds
them with FORMA-Open and computes the form distance d_F (calibrated, mm) and the shape distance d_P with the
evaluation code. Expected output (CPU; the last digit can change with the eigensolver):

```text
view original n= 9022  area 41904 mm^2  log S 4.0931
view remesh   n= 6341  area 39361 mm^2  log S 4.0951
view original n= 9022  area 33852 mm^2  log S 3.9727
same identity, other discretization    d_F 0.7535  d_P 0.0462
different identity                     d_F 8.7243  d_P 0.3611
```

The same example with the FORMA-DGCNN-Open weights (seed 1234, DGCNN encoder, same recipe and target):

```bash
python3 tools/forma_open_example.py --seed 0 --model dgcnn-open
```

```text
view original n= 9022  area 41904 mm^2  log S 4.1061
view remesh   n= 6341  area 39361 mm^2  log S 4.0995
view original n= 9022  area 33852 mm^2  log S 3.9808
same identity, other discretization    d_F 1.1099  d_P 0.0551
different identity                     d_F 8.9206  d_P 0.3017
```

`weights/FORMA-Open/README.md` and `weights/FORMA-DGCNN-Open/README.md` describe the checkpoints, their units,
calibration and dependencies.


## Reproducing the tables and figures

From the aggregated results, from the root of the repository. Generators marked "stdlib" need only the Python standard library
(Python 3.8 or later); the others need the environment above. They write LaTeX into `figures/tables/` or
`figures/snippets/` and figures into `figures/output/` (new folders), or rewrite the `results.md` and `rows.tex` next to
their inputs with the same bytes: `sha256sum -c SHA256SUMS` checks this after the commands. Every row of `paper_*.tex`
carries the source `<file>:<line>` of each cell. All commands of the table were run, as written, from the repository.
Every cell of the paper with a confidence interval (1,455 `\ci{}` and `\pd{}` cells) has its three numbers in one row of an
included file.

| Paper item | Command | Inputs (under `experiments/runs/evidence/` unless stated) |
|---|---|---|
| Tab. "Agreement with form (FR) and shape (SR)"; App. "Complete matrix" (Tabs. "All distances against FR" and "All distances against SR"); App. "Landmark noise and the detector" (Tab. "Landmark sensitivity"), "Late interaction"; App. "Ava-256 protocol" (Tab. "Pre-specified tests on Ava-256"); additional tables (see "Additional results") | `python3 figures/scripts/paper_tables.py` (stdlib) | `full_matrix/spearman.csv`, `ava256_conf/desc/spearman.csv`, `ava256_conf/conf/rules.csv`, `posthoc/mm_agreement/fits/canonical_appendix/`, `posthoc/fit_standard/spearman.csv`, `posthoc/single_fr/spearman.csv`, `robustness_hyperparameters/`, `protocols/noise_landmark/spearman.csv`, `late_interaction/deltas.csv`, `e1/summary.md` |
| App. "Discretization cost and invariance" (other than the fit rows) | `python3 experiments/cross_discretization/cd_tex.py` (stdlib) | `cross_discretization/` |
| App. "Sensitivity of the references to canonical alignment" | `python3 experiments/gt_alignment_sensitivity/gas_tex.py` (stdlib) | `gt_alignment_sensitivity/` |
| App. "Robustness to hyperparameters" (Tab. "Sensitivity of $d_F$ to $c$") | `python3 experiments/c_sensitivity/cs_tex.py` (stdlib) | `c_sensitivity/` |
| App. "Ranking stability across discretizations and templates": the tables that Fig. "Ranking stability when the mesh of one identity changes" replaced (other than the fit rows) | `python3 experiments/rank_stability/rs_tex.py` (stdlib) | `rank_stability/` |
| Tab. "Registration on a shortlist" | `python3 experiments/retrieve_verify/rv_tex.py` (stdlib) | `retrieve_verify/metrics.csv` |
| App. "Competitor details" (Tab. "The two readings of the composed fits") | `python3 experiments/mm_agreement/ma_dae.py tex` | `posthoc/mm_agreement/fits/`, `posthoc/todo_20261029/f_dae_med.csv` |
| Fit rows of Tab. "Agreement with form (FR) and shape (SR)" (checks against the sources) | `python3 experiments/mm_agreement/ma_tabmain.py report` | `posthoc/mm_agreement/fits/canonical_comp/` |
| Tab. "Form-distance accuracy on unseen Ava-256" and App. "Agreement in millimeters" (fit rows) | `python3 experiments/mm_agreement/ma_fits.py report` | `posthoc/mm_agreement/fits/`, `trainer_v3/factorized_calibration.csv`, `massive_eval/calib/` |
| Tab. "Form-distance accuracy on unseen Ava-256" and App. "Agreement in millimeters" (other rows) | `python3 experiments/mm_agreement/ma.py report` | `posthoc/mm_agreement/` |
| Tab. "Direct reading, rescaling and composition" | `python3 experiments/runs/evidence/posthoc/composition_mech/cm.py tex` | `posthoc/composition_mech/` |
| App. "Training recipe": the table that Fig. "Loss ablation" replaced | `python3 experiments/runs/ablation_loss/abl_eval.py render --out experiments/runs/ablation_loss/results/delta_e040` | `experiments/runs/ablation_loss/results/delta_e040.csv`, `delta_e040.json` |
| The diagnosis of the gap to a single FR code (additional result) | `python3 experiments/runs/evidence/posthoc/decomp_diag/dd.py report`; `python3 experiments/runs/evidence/posthoc/single_fr/sf.py report` | `posthoc/decomp_diag/`, `posthoc/single_fr/` |
| Original-fit rows of App. "Complete matrix" | `python3 experiments/fit_standard/std_read.py report` | `posthoc/fit_standard/` |
| Tab. "Size head" (FORMA-Compact, Full and Open rows), FORMA-DGCNN rows of App. "Agreement in millimeters", Tab. "Size in identity recognition" | values read directly | `dgcnn_open/mm/s1234/size.csv`, `dgcnn_open/mm/`, `posthoc/dgcnn/mm/`, `posthoc/dgcnn/ava/`, `dgcnn_open/famos_id/` |
| App. "Retrieve, then verify" (Tab. "Retrieve, then verify with other shortlists") | values read directly | `posthoc/retrieve_ext/metrics.csv` |
| App. "Cross-template comparison" (FORMA, rigid ICP, NICP and NoW rows) | values read directly | `cross_template/spearman.csv`, `cross_template/deltas.csv` (common region, exclusions as in the table) |
| Fit rows of App. "Cross-template comparison", "Discretization cost and invariance" and "Ranking stability across discretizations and templates" | values read directly | `posthoc/mm_agreement/fits/canonical_appendix/` (`xtemplate.csv`, `cost.csv`, `invariance.csv`, `rankstab.csv`) |
| App. "FORMA-Full and FORMA-Open", App. "Non-rigid ICP: residual versus correspondence" | values read directly | `massive_eval/`, `nicp_corr/` |
| App. "Agreement in millimeters" (per-vertex differences, fit rows) | values read directly | `posthoc/pervertex/corr_error/` |
| App. "Cost" (Tab. "Cost of all pairs of 10,000 meshes": rows measured end to end on 10,000 synthetic meshes); time and factor columns of the fit rows of the retrieve-then-verify tables | `python3 experiments/runs/evidence/posthoc/cost_e2e/cost_rows.py` (stdlib; rewrites `rows.tex`, identical to the included one; `--check` compares without writing) | `posthoc/cost_e2e/rows.tex`, `posthoc/cost_e2e/results.md`, `posthoc/cost_e2e/synth/*.json`, `posthoc/cost_e2e/cpu/cpu_dn.json`, `posthoc/cost_e2e/cpu/forma_e2e.json`, `posthoc/cost_e2e/cpu/scale_inputs.json`, `posthoc/cost_e2e/cpu/sacct_summary.json`, `posthoc/retrieve_ext/metrics.csv` (measured with `fit_e2e.py` and `forma_cpu.py` of the same folder, which need the synthetic meshes) |
| Tab. "Agreement and cost on 200 unseen Ava-256 subjects" (NoW error and metric columns); App. "Metric properties" | `python3 experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.py tex`; `python3 experiments/runs/evidence/posthoc/capabilities/triangle/triangle.py tex`; `python3 experiments/runs/evidence/posthoc/todo_20261029b/axioms_ext.py tex` | `posthoc/capabilities/`, `posthoc/todo_20261029b/`, `posthoc/todo_20261029/g_axioms.csv` |
| App. "Why the composition helps" (Fig. "Sensitivity of the composition to $k$"; `ks.py tex` also writes the table it replaced, and `eb.py tex` the per-pair error bound, both additional results) | `python3 experiments/runs/evidence/posthoc/k_sensitivity/ks.py tex`; `python3 experiments/runs/evidence/posthoc/errbound/eb.py tex` | `posthoc/k_sensitivity/`, `posthoc/errbound/` |
| Tab. "Form-distance accuracy on unseen Ava-256" and App. "Agreement in millimeters" (FORMA-DGCNN-Open rows) | `python3 experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.py tex` | `dgcnn_open/tab4/`, `posthoc/todo_20261029b/fd_dgcnn_open_dae.csv` |
| Identity check without the references (additional result; `additional_results/identity_check.tex`) | `python3 experiments/runs/evidence/posthoc/ident_external/ie.py report` (checks that `table.md` and `rows.tex` equal `results.json`) | `posthoc/ident_external/` (protocol: `PROTOCOL.md`; its SHA-256 is in `PROTOCOLS.md`) |
| App. "Competitor details" (Tab. "The two readings of the composed fits", FORMA-DGCNN rows); App. "Robustness to hyperparameters" (Tab. "Sensitivity of $d_F$ to $c$", FORMA-DGCNN columns) | `python3 experiments/runs/evidence/posthoc/gapfill/fit_readings/fr_dg.py report`; `python3 experiments/runs/evidence/posthoc/gapfill/csens/csens_dg.py report` | `posthoc/gapfill/fit_readings/`, `posthoc/gapfill/csens/`, `posthoc/mm_agreement/fits/canonical_appendix/` |
| Fig. "What additional alignment removes", Fig. "Agreement versus cost", App. "Ava-256 protocol" (Fig. "Pre-specified tests on Ava-256"), App. "Size contribution and ranking loss" (figure), App. "FORMA recognition on FaMoS" (expression figure) | `python3 experiments/runs/evidence/posthoc/fig_ladder_short/fig_ladder_short.py`; `python3 experiments/runs/evidence/posthoc/cost_e2e/pareto/fig_pareto_v2.py`; `python3 figures/scripts/fig_size_share.py`; `python3 figures/scripts/fig_ava_forest.py` (reads `ava256_conf/conf/rules.csv`); `FORMA_GNM_NPZ=<path>/gnm_head.npz python3 figures/scripts/fig_famos_expr.py` (GNM Head model, see "Installation and example") | the sources listed in each `*.sources.txt` written next to the figure; facts behind the Pareto caption in `posthoc/cost_e2e/pareto/CAPTION_FACTS.md` |
| Tab. "Changing the mesh"; FORMA-DGCNN rows of App. "Discretization cost and invariance", "Cross-template comparison", "Ranking stability across discretizations and templates" | values read directly | `posthoc/xdisc_dgcnn/` (`rows.tex`, `results.json`), `posthoc/gapfill/xtemplate/`, `posthoc/gapfill/xdisc_inv*/`, `posthoc/gapfill/rankstab_xt/` |
| Tab. "Registration on a shortlist" (FORMA-DGCNN-Open and FaMoS times) and App. "Retrieve, then verify" | values read directly | `posthoc/cost_famos/`, `posthoc/retrieve_dgcnn_open/`, `posthoc/gapfill/retrieve/` |
| App. "Geometric definitions and evaluation populations" (units, size share, reference maps) | values read directly | `posthoc/units_audit/`, `size_share/`, `posthoc/ref_space_doc/table.tex` |
| App. "Training recipe" (FORMA-DGCNN-Open verdict, point encoders, single FR code) | values read directly | `dgcnn_open/verdict/`, `experiments/point_variants/README.md`, `posthoc/fullfr_todo/`, `posthoc/gapfill/full_fr/` |
| App. "FORMA recognition on FaMoS" (expression strata, size, "Supervised expression calibration") | values read directly | `famos_domain/`, `famos_calib/` (rules in `RULES.md`), `massive_eval/famos_calib/`, `posthoc/gapfill/famos_zs/`, `posthoc/famos_composed/` |
| App. "Ranking reconstruction methods" (the Kendall $\tau$ list of the section) | values read directly | `now_ranking/results.md` (rows rigid ICP + Chamfer, FORMA-Compact, raw Chamfer and the paired differences) and `massive_eval/now_ranking/results.md` (FORMA-Full and FORMA-Open rows), with the CSV files next to them (rules in `now_ranking/RULES.md`) |
| App. "Cost" (standard fits measured end to end; times on FaMoS and on CPU) | values read directly | `posthoc/cost_e2e_std/`, `posthoc/cost_e2e/cpu/`, `cost_comparison_ext/` |
| Cells added last to the supplementary tables (fit readings and the fit ladder, sensitivity to $c$, discretization and cross-template cells, transfer sensitivity, FaMoS, retrieve-then-verify, human agreement, composition, size head, cost, metric axioms, descriptive Ava-256 differences, alignment keys) | values read directly | `posthoc/supp_fill/<item>/`: the script and its `.sbatch`, `rows.tex` (all except S31, S45 and E_descriptive) and the aggregated checks and results: `results.json` (S6, S7, S19, S32 also `results_gw.json` and `results_gw_repro.json`, S39, S47, S48 also `results_other_seeds.json`, S52 also `audit_ids.json`, `cost`, `fit_ladder`, `size`, `transfer_sensitivity`), `checks.json` (S14, S31) and the folders `posthoc/supp_fill/S14_fit_readings/compact/` and `posthoc/supp_fill/S14_fit_readings/open/` (S14), `posthoc/supp_fill/S19_csens/cs/` (S19), `posthoc/supp_fill/S9_gtalign_keys/gas/` (S9, no `results.json`), `posthoc/supp_fill/transfer_sensitivity/eval/` (per source), `controls.json` (S46), `check.json` (S45, a check of printed values only); `posthoc/supp_fill/F_cost_10k/` holds only the sources of the cost figure. `posthoc/supp_fill/rows_20261120/` holds the rows delivered last (`*.rows.tex`) with their unrounded values (`*.json`): E_descriptive (paired differences to ULRSSM and Gromov-Wasserstein on Ava-256), S31 (metric axioms), S39 (NoW row of the cross-template table) and S48 (other seeds of the retrieve-then-verify table); its `fig_retrieve_verify.values.csv` lists the rank-1 for every $k$ of all the rows and seeds of that table, not only the seed-1 rows drawn in the figure. `posthoc/supp_fill/rows_20261122/` holds three values added on 22 November with their script `posthoc/supp_fill/R22/r22.py` (+ `r22.sbatch`): composed rigid ICP against FORMA-Full and FORMA-Open on Ava-256, the per-mesh time of the landmark detector, and the Ava-256 template built from the 56 calibration subjects against the one from all 256. Each script needs the data and the LaTeX source of the paper, which are not included |
| App. "Human study" (Tab. "Agreement of each distance with human similarity choices"; the script of the figure of the agreement with participants is in `posthoc/fig_supp/`) | values read directly | `posthoc/human_agreement/` (`table.tex`, `capabilities_human.tex`, `results.json`: aggregates per method and stratum and counts, no individual response), `posthoc/supp_fill/S52_human_agreement/` (FORMA-DGCNN rows; `audit_ids.json`: the study identities against the training and calibration identities) |
| Fig. "Loss ablation", Fig. "Ranking stability when the mesh of one identity changes", Fig. "Rank-1 on FaMoS when rigid ICP re-ranks the top $k$ encoder candidates" | `mkdir -p <dir>`; `python3 figures/scripts_author/make_supp_figs.py figures/scripts_author/source_tables_for_figs.tex <dir>`; `python3 figures/scripts_author/make_retrieve_fig.py <dir>` (Matplotlib; `<dir>` outside `figures/scripts_author/`, which holds the reference CSVs) | `figures/scripts_author/source_tables_for_figs.tex` (the tables that the first two figures replaced; their numbers are in `experiments/runs/ablation_loss/results/delta_e040.csv`, `rank_stability/`, `posthoc/xdisc_dgcnn/rank_stability_xdisc/`, `posthoc/xdisc_dgcnn/rank_stability_xtemplate/` and `posthoc/gapfill/rankstab_xt/`); the seed-1 values of the retrieve figure are written in the script (rows of Tab. "Retrieve, then verify on FaMoS"); `figures/scripts_author/*.values.csv` are the drawn values, written again with the same content by the commands; `figures/scripts_author/README.md` |


Not runnable from the repository alone: `experiments/mm_agreement/ma_appendix.py tex` and the `tex` steps of
`experiments/runs/evidence/posthoc/supp_fill/` and `posthoc/fig_supp/` compare their output with the LaTeX source of the
paper (not included); `experiments/retrieve_verify/rv_ext.py eval` needs the distance matrices of the evaluated meshes;
`experiments/pervertex/pv_corr.py` needs the unified reference space; `experiments/point_variants/dgcnn/dg_report.py`
needs the full evaluation folders of the DGCNN arms; `posthoc/cost_famos/forma_famos.py report` needs the timing work
folder of the run; the `tex` step of `experiments/famos_domain/size_forma.py` reads the LaTeX source of the paper. The
frozen Ava-256 run (`experiments/ava256/FROZEN.md`) is a historical record: its job script `experiments/ava256/conf.sbatch` and
the spec `experiments/ava256/spec/ava256.json` are not included, nor the per-step outputs of its shakedown
(`experiments/runs/evidence/ava256_conf/shakedown/`), whose outcomes are tabulated in the protocol.
`experiments/backbone_ablation/test_launch_env.sh`, `bb_ablation.sh` and `launch_v2.sh` call the launcher
`experiments/scaling_pilot/launch.sh` of the original repository, which is not included. The CSV files these scripts summarize are included.

## Additional results

Tables not shown in the paper, as LaTeX with the macros of the paper, in `additional_results/`:

- `supp_tab_xtemplate_inv.tex` (cross-template same-identity invariance within the common facial region) and
  `supp_tab_xtemplate_strict.tex` (stricter comparison sets S1 and S3), from `cross_template/spearman.csv`,
  `cross_template/deltas.csv`, `posthoc/xdisc_dgcnn/` and `posthoc/gapfill/xtemplate/`;
- `supp_tab_xtemplate_patch.tex` (full-patch variant of the cross-template comparison; its per-source evaluation folders
  are not included);
- `supp_tab_famos_zs_c1.tex` (FORMA on raw FaMoS scans with $d_F$ at $c = 1$), from `posthoc/famos_size/size.csv`,
  `posthoc/gapfill/famos_zs/` and `posthoc/supp_fill/S46_famos_zs/rows.tex`;
- `supp_tab_singlefr.tex` (diagnosis of the gap to a single FR code), from `posthoc/decomp_diag/` and `posthoc/single_fr/`;
- `identity_check.tex` (identity check without the references on near-neutral FaMoS frames: every method above an AUC
  of 0.999), from `posthoc/ident_external/`.

The composed fits read on the region of each model (model-region reading, not in Tab. "The two readings of the composed
fits") are in `posthoc/gapfill/fit_readings/app/deltas.csv` (rows with `regione` = `modello`) and
`posthoc/supp_fill/S14_fit_readings/{compact,open}/dae_med.csv` (rows with `lettura` = `model region`). Paths are under
`experiments/runs/evidence/`.

## Reproducing the models

All three models use the same encoder (DiffusionNet, width 128, 4 blocks, latent 256, factorized head: log size `s`
and size-free shape `u`), the same loss weights and EMA 0.999. The target of every model is defined on the unified
reference space (common face region, reference shape and area weights). That space is rebuilt with the included code
from the source datasets (`v3_work/unified_gt/pipeline.sbatch`); it is not included, because it is derived from
non-open sources (`release/LICENSE_MATRIX.md`). Exact reconstruction of the evaluated reference space also needs the 500
BFM 2009 REMESH meshes (`v3_work/unified_gt/domains.py`; they have no model coefficients) and other restricted
inputs that cannot be redistributed: the repository alone does not reproduce the complete evaluated benchmark. The launchers were written for a Slurm cluster: partitions, nodes and
paths are placeholders.

**FORMA-Open.** Sources `open_core` (GNM Head, ICT-FaceKit, FLAME 2023 Open). 230,000 steps (230 epochs of 1,000),
learning rate 1e-4, then 1e-5 from step 207,000, seed 1234. One node with 3 NVIDIA A10 GPUs (24 GB) and 30 CPU cores
(18 producer processes); 2 days 12 h 34 min of wall-clock time in one job.

```bash
RELEASE_SET=open bash experiments/massive/launch.sh a10 3 230000 <time>
```

`launch.sh` submits `v3_work/stream/slurm/massive.sbatch`, whose body `v3_work/stream/slurm/massive_node.sh` starts the
producers and runs on each rank (recorded line in `training_records/FORMA-Open/launch.txt`; parsed arguments in
`config.json` and `launch_command.txt` of the same folder; `<evidence>` is `experiments/runs/evidence`, `<c3f>` is defined below):

```bash
v3_work/stream/train_stream.py --stream <ring> --stream-reuse 4 --stream-rot 0 --stream-sources open_core \
  --stream-log-views --stream-wait-s 1800 --total-steps 230000 --steps-per-epoch 1000 --epochs 230 \
  --data_dir datasets/REMESH/npz_data_topo_500_withops_areanorm --no-cache --device cuda --model xyz_dn \
  --latent_dim 256 --width 128 --n_blocks 4 --dropout 0.1 --pool_mode meanmax --k_spec 0 --no-log_spec --eig_k 300 \
  --batch_subjects 5 --lr 1e-4 --weight_decay 1e-6 --grad_clip 1.0 --train_level mixed \
  --train_pair_mode cross_topology --lambda_subject 1.0 --lambda_mesh 1.0 --lambda_rank 0.5 --use_id_loss \
  --lambda_id 0.25 --rank_margin 0.05 --rank_pairs 1024 --rank_tau 0.02 --rank_hard_frac 0.7 \
  --max_meshes_per_subject_train 6 --max_meshes_per_subject_eval 6 --max_subjects_eval_train 16 \
  --preload_eval_workers_train 2 --p_noise 0.6 --sigma_min 5e-4 --sigma_max 2e-2 \
  --noise_modes translation,rotation,jitter --noise_mode_weights translation=4,rotation=2,jitter=1 \
  --rigid_rot_deg 12.0 --rigid_rot_deg_min 0.5 --rigid_trans_scale 0.03 --rigid_trans_scale_min 0.001 \
  --sigma_min_eval 1e-3 --sigma_max_eval 0.1 --n_sigma_eval 6 --eval_mode average --batch_subjects 5 \
  --max_meshes_per_subject_train 6 --lr-steps 207000:1e-5 --stream-batch-domains single --stream-log-batches 200 \
  --forward groups --fast-data --ema-decay 0.999 --train-threads 4 --eval_every 23 --save_every 8 --seed 1234 \
  --runs_root <out>/runs --log-every 50 --ckpt-minutes 20 --area robust --area-robust smooth --dropout 0.0 \
  --gt-keep-scale --input-norm global --scale-table <evidence>/stream/scale_remesh500.npz \
  --stream-scale 0 --head factorized --size-table datasets/CANONICAL_GT/train/centroid_size_bfm_ict_gnm.npz \
  --scale-aug 0.8,1.25 --gt-scale 1.0443110687645034 --stream-gt sr \
  --dist_npz <c3f>/gt_sr.npz
```

The producers (`v3_work/stream/producer.py`; configuration and counts in `training_records/FORMA-Open/producers.json`)
generate 6 views per identity with seed `[seed, process, group]`. `training_records/FORMA-Open/views_used.npz` records
every view the trainer used: domain, label, expression, seed tuple `seed0, seed1, seed2`, view index `vi`, noise seed,
vertex count, area, size `S`, first use. `v3_work/stream/regen.py` regenerates a view from its seed tuple and the
recipe rebuilt from the same flags (`release/regen/README.md`, Sec. 3). The file packs the 690 per-shard logs of the
run; this restores them, with byte-identical arrays, for `v3_work/stream/views_log.py`:

```bash
python3 tools/pack_views.py unpack training_records/FORMA-Open/views_used.npz <dir>
```

**FORMA-Full.** The same command with `--stream-sources release` (all eight training sources; FaMoS without its test
subjects and held-out persons), `--total-steps 330000 --epochs 330 --lr-steps 297000:1e-5 --eval_every 33`.
One node with 3 GPUs: 82.9 hours over three job segments, starting on three NVIDIA A100 GPUs (40 GB; a requeue
resumed from the checkpoint) and resuming on three NVIDIA A10 GPUs (24 GB) for the continuation (same number of GPUs,
so the global batch does not change).

```bash
RELEASE_SET=full bash experiments/massive/launch.sh a100 3 330000 <time>
# continuation in the same run folder:
STREAM_OUT=<run folder> RELEASE_SET=full bash experiments/massive/launch.sh a10 3 330000 <time>
```

**FORMA-Compact.** Factorized arm of the C3F cell (BFM 2009, ICT and GNM identities; store of precomputed operators).
21,096 steps (72 epochs of 293), learning rate 1e-4 (the step to 5e-5 at 81,747 falls after the end), seeds 1234 and
2345. One NVIDIA A100 GPU (40 GB) and 8 CPU cores per seed; 5 h 07 min (seed 1234) and 5 h 05 min (seed 2345).
Launchers: `v3_work/trainer/ablations/c3f/launch_factorized.sh` (data and store: `build_factorized_data.sbatch`,
`build_store.sbatch`; second seed: `prepare_fr.sbatch`), then

```bash
FORMA_V3_ARM=factorized bash experiments/submit.sh v3_work/trainer/ablations/c3f/train.sbatch                    # seed 1234
FORMA_V3_ARM=factorized FORMA_V3_SEED=2345 bash experiments/submit.sh v3_work/trainer/ablations/c3f/train.sbatch  # seed 2345
```

The body `v3_work/trainer/ablations/c3f/train_body.sh` records the command. Seed 1234, with paths as placeholders
(seed 2345: `--data-spec <c3f>/spec_s2345.json --seed 2345`):

```bash
v3_work/trainer/train_v3.py --total-steps 21096 --steps-per-epoch 293 --split-json <c3f>/split.json \
  --data-spec <c3f>/spec.json --store <store> --frozen-heldout experiments/data_scale/heldout_frozen.json \
  --train-threads 8 --domain-blocked --eval_domain bfm --gt-keep-scale --lr-steps 81747:5e-5 --cache-workers 8 \
  --device cuda --model xyz_dn --latent_dim 256 --width 128 --n_blocks 4 --dropout 0.1 --pool_mode meanmax \
  --k_spec 0 --no-log_spec --eig_k 300 --batch_subjects 5 --lr 1e-4 --weight_decay 1e-6 --grad_clip 1.0 \
  --train_level mixed --train_pair_mode cross_topology --lambda_subject 1.0 --lambda_mesh 1.0 --lambda_rank 0.5 \
  --use_id_loss --lambda_id 0.25 --rank_margin 0.05 --rank_pairs 1024 --rank_tau 0.02 --rank_hard_frac 0.7 \
  --max_meshes_per_subject_train 6 --max_meshes_per_subject_eval 6 --max_subjects_eval_train 16 \
  --preload_eval_workers_train 2 --p_noise 0.6 --sigma_min 5e-4 --sigma_max 2e-2 \
  --noise_modes translation,rotation,jitter --noise_mode_weights translation=4,rotation=2,jitter=1 \
  --rigid_rot_deg 12.0 --rigid_rot_deg_min 0.5 --rigid_trans_scale 0.03 --rigid_trans_scale_min 0.001 \
  --sigma_min_eval 1e-3 --sigma_max_eval 0.1 --n_sigma_eval 6 --eval_mode average --epochs 72 --eval_every 6 \
  --save_every 36 --seed 1234 --dist_npz <c3f>/gt_sr.npz --runs_root <out> --forward sequential --fast-data \
  --ema-decay 0.999 --ckpt-minutes 20 --log-every 500 --area robust --area-robust smooth --sampler balanced \
  --domain-alpha 0.0 --input-norm global --scale-table <c3f>/scale_table.npz --dropout 0.0 --head factorized \
  --size-table datasets/CANONICAL_GT/train/centroid_size_bfm_ict_gnm.npz --scale-aug 0.8,1.25 \
  --gt-scale 1.0443110687645034 --size-mask-domains bfm
```

In both commands `<c3f>` is `experiments/runs/evidence/trainer_v3/ablations/c3f`. Its `split.json` and `spec.json` are included (data
paths are placeholders); the targets, the scale table and the spec of the second seed come from the launchers above.

## Data

Nothing below is included. Model files go where `v3_work/mm/loaders.py` looks for them, or where the environment
variable `FORMA_MM_<NAME>` points. `release/regen/README.md` (Sec. 1) and `release/LICENSE_MATRIX.md` give the details.

| Dataset | Official distributor | License | What to download | Where | Used by (splits, protocols) |
|---|---|---|---|---|---|
| GNM Head | official GNM Head release | Apache-2.0 | `gnm_head.npz` | `FORMA_MM_GNM` | training of all models; held-out set; `experiments/data_scale/split_scale_all.json` |
| ICT-FaceKit (Light) | official ICT-FaceKit repository | MIT | `FaceXModel` | `FORMA_MM_ICT` | training of all models; `experiments/data_scale/split_scale_all.json` |
| FLAME 2023 Open | official FLAME website | CC BY 4.0 with the Open Model terms | `flame2023_Open.pkl`; the `face` mask `FLAME_masks.pkl` (separate terms) | `FORMA_MM_FLAME2023`, `FORMA_MM_FLAME_MASKS` | training of FORMA-Open and FORMA-Full |
| BFM 2009 | official Basel Face Model 2009 release (University of Basel) | non-commercial license agreement | the 500 training meshes of FORMA-Compact: REMESH meshes on the BFM 2009 topology, crop p23470 (23,470 of the 53,215 vertices of the 3DDFA topology). Their model coefficients and the generator that drew them are not available, so they cannot be redrawn from the model; `v3_work/unified_gt/domains.py` reads the meshes | `datasets/REMESH` (`v3_work/unified_gt/domains.py`) | training of FORMA-Compact; `experiments/runs/evidence/trainer_v3/ablations/c3f/split.json`, `experiments/data_scale/split_scale_all.json` |
| BFM 2019 | official BFM 2019 website | non-commercial agreement | `model2019_bfm.h5`, converted to `.npz` (`v3_work/mm/bfm2019_convert.py`) | `FORMA_MM_BFM2019` | training of FORMA-Full (stream domain `bfm2019`) |
| FaceScape (bilinear model v1.6) | official FaceScape release | FaceScape license agreement | `facescape_bm_v1.6_847_300_52_id.npz` | `FORMA_MM_FACESCAPE` | development matrix; `experiments/runs/evidence/diagnostics/d3/pools/facescape/subjects.json` |
| HIFI3D | official HIFI3D repository | research use, model terms of the release | `AI-NEXT-Shape.mat` | `FORMA_MM_HIFI3D` | development matrix; pools in `experiments/runs/evidence/diagnostics/d3/pools/hifi3d/`, `e2/hifi/`, `e3/hifi/` |
| FaceVerse (v2) | official FaceVerse repository | code BSD-2-Clause; model terms not declared | `faceverse_simple_v2.npy` | `FORMA_MM_FACEVERSE` | development matrix; pools in `d3/pools/faceverse/`, `e2/fv/`, `e3/fv/` |
| FaMoS | official TEMPEH / FaMoS portal | individual non-commercial license | registrations and test scans | `datasets/FAMOS` (`experiments/famos/famos_common.py`) | test domain and recognition; `experiments/famos/split.json`; protocol `experiments/runs/evidence/external_famos_id/PROTOCOL.md` |
| Ava-256 | official Ava-256 repository | CC BY-NC 4.0 | metadata, frame lists and registrations of the protocol captures (`experiments/ava256/ava_download.py`) | `datasets/AVA256` | confirmatory evaluation; `experiments/ava256/split.json`; protocol `experiments/ava256/PROTOCOL_CONFIRMATORY_candidate.md` |
| Multiface | official Multiface release | CC BY-NC 4.0 | captures of the 13 subjects of the pair protocol | `datasets/Multiface` | `experiments/multiface/pairs_protocol.json` |
| NoW | official NoW portal | non-commercial license | images, landmarks, validation scans | `FORMA_NOW_DIR` | reconstruction ranking (`experiments/recon/`) |
| FLAME 2020 | official FLAME website | non-commercial, no distribution | `generic_model.pkl` | `v3_work/mm/loaders.py` | a dependency of the reconstruction of the reference space of the targets (common region and maps, `v3_work/unified_gt/`); not needed to train or evaluate with the space already built, and not a training source of any model |

## Splits and protocols

The split files keep the subject identifiers of the original datasets, so that the same subjects can be selected
again from the official releases. They are JSON: lists of identifiers per role, with the rule and the counts.

| File | Content | Generator |
|---|---|---|
| `experiments/ava256/split.json` | Ava-256 calibration (56) and evaluation (200) subjects; order by SHA-256 of the recorded salt plus the identifier | rule in the file |
| `experiments/famos/split.json` | FaMoS TEST (the subjects of the official test scans) and TRAIN | `experiments/famos/famos_split.py` |
| `experiments/data_scale/split_scale_all.json`, `experiments/data_scale/heldout_frozen.json` | training and frozen held-out identities of the BFM, ICT and GNM generators | `experiments/data_scale/make_scale_split.py` |
| `experiments/runs/evidence/trainer_v3/ablations/c3f/split.json`, `spec.json` | training set and data spec of FORMA-Compact (cell C3F) | `experiments/evidence/e1_factorial/make_e1_splits.py` |
| `experiments/runs/evidence/diagnostics/d3/pools/*/subjects.json`, `experiments/runs/evidence/e2/*/subjects.json`, `experiments/runs/evidence/e3/*/*subjects.json` | evaluation pools of FaceScape, HIFI3D, FaceVerse (synthetic identities, drawn with the seeds in the docstring of `experiments/full_matrix/fm_eval.py`) | the protocols of D3, E2, E3 |
| `experiments/multiface/pairs_protocol.json` | Multiface subjects, frame counts and sampled pairs per class | `experiments/multiface/make_pairs_protocol.py` |

The pairs of the main benchmark (cross-topology and same-topology rows) are not stored: `experiments/full_matrix/fm_eval.py`
rebuilds them deterministically (`all_cross_rows`, described in its docstring).

`PROTOCOLS.md` lists every protocol, pre-registration and amendment with its SHA-256 as committed and its first and
last commit day. The confirmatory evaluation on Ava-256 was pre-registered and frozen before the test data were read:
protocol `experiments/ava256/PROTOCOL_CONFIRMATORY_candidate.md`, freeze record `experiments/ava256/FROZEN.md`,
manifests `experiments/ava256/freeze_manifest.json`; its decision rules and thresholds are in the protocol, and
`PROTOCOLS.md` reports the hashes of the frozen code. Other pre-registrations: the parametric fits
(`experiments/runs/evidence/baselines_param/PROTOCOL.md`), the human study (`experiments/human_study_v2/PROTOCOL.md`),
the factorized model (`experiments/runs/evidence/trainer_v3/factorized_protocol.md`), the backbone ablation
(`experiments/backbone_ablation/PLAN_v2.md`) and the guided fit (`experiments/guided_fit/PREREG_G1.md`). Analyses
added later are marked post hoc in the paper.

## Licenses and intended use

The code is released under the MIT license (`LICENSE`); `diffusion-net/` is third-party code under its own MIT
license (`diffusion-net/LICENSE`). The protocols, aggregated results and training records are released under CC BY 4.0.
The FORMA-Open and FORMA-DGCNN-Open weights are not included: their training data come only from open generators, but
their target depends on non-open sources through the reference space (`weights/FORMA-Open/README.md`), and their
redistribution is under license review. The datasets keep their own licenses (table above): the repository holds
identifiers and seeds, not their data. `LICENSES.md` lists every component; `release/LICENSE_MATRIX.md` gives sources,
redistribution and attributions.


`training_records/FORMA-Open/views_used.npz` records the seed of every training view of FORMA-Open (domain, label,
expression, seed tuple, view index, noise seed, vertex count, area, size, first use), for `v3_work/stream/regen.py` and
`v3_work/stream/views_log.py`. It holds no mesh and no data of the licensed datasets: the identities of the open
generators are redrawn from the seeds.

Protocols: the documents listed in `PROTOCOLS.md` are kept as registered, with their amendments. They are translated
and edited only to remove identifying information, local paths and notes on the internal organisation of the work
(reviews made during the work are called "internal review"); methods, decisions, numbers and dates are unchanged. The
committed SHA-256 refers to the original files; `PROTOCOLS.md` also gives the SHA-256 of each copy in this repository. One editorial change was made for this release: in
`experiments/human_study_v2/PROTOCOL.md`, the references to two files that are not included (the page of the study and
the file with the hash) are reworded; the hash is in `PROTOCOLS.md`.

## Integrity

```bash
sha256sum -c SHA256SUMS
```

Local paths, host names, cluster partitions, job and commit identifiers and personal names are replaced with
placeholders (`<local-path>`, `<host>`, `<partition>`, `<job>`, `<commit>`, `anonymous`); the experiment folder is named
`experiments/` and the project `FORMA`.

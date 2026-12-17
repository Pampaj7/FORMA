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
behind the tables and figures, the subject splits and the training records of FORMA-Open.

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

## Glossary of non-English identifiers

Python identifiers are kept as written, and some data names (column names, keys, values) could not be renamed without changing the code; their meaning is listed here.

| Identifier | Meaning |
|---|---|
| `"## Lettura" (cd_eval.py)` | reading: marker searched in the existing results.md to preserve the hand-written text, kept |
| `"## Spearman con <GT>, lettura <kind>" and "## Test di invarianza" (cd_eval.py, cd_tex.py)` | Spearman with <GT>, reading <kind> / invariance test: section-header prefixes parsed by cd_tex.py from results.md, kept in the original language (the rest of each header is translated) |
| `"(em. 4, non cal.)"` | "(am. 4, non-cal.)": amendment 4, non-calibrated (method label in the csv) |
| `"(lettura non dichiarata)" / "testa adattata" / "(landmark del rilevatore, lmk_det)"` | (undeclared reading) / fitted head / (detector landmarks, lmk_det): method labels stored in csv files, kept as data |
| `"(patch metrica)"` | (metric patch) (criterion value in within_method.csv) |
| `"75 scansioni delle sequenze B, 252 divisioni"` | value of the insieme column: 75 scans of the B sequences, 252 splits (not translated) |
| `"<label>, d_F non cal."` | <label>, uncal. d_F (method label stored in csv files, kept as data) |
| `"<label>, mm (media dei due versi)"` | <label>, mm (mean of the two directions): plug-in reading label, kept as data |
| `"HIFI3D mesh-pair senza crop"` | "HIFI3D mesh-pair without crop" (column name in curve.md) |
| `"NoW originale - NoW metrical"` | original NoW - metrical NoW (delta type, data value) |
| `"[fail]" / "[ok]"` | worker status (compared) |
| `"con noisy" / "senza noisy"` | with noisy / without noisy (group keys, not translated) |
| `"controllo: C3M e123 su A10, ..."` | check: C3M e123 on A10 (method label) |
| `"differenza 20 - 5"` | difference 20 - 5 (quantity value in csv files, data) |
| `"faceverse_expr (senza flip, ora)" etc.` | evaluation-set keys in normals.json: without/with flip, now/before (not translated) |
| `"ingresso globale ... L0 100 mm"` | "global input ... L0 100 mm" (training log line) |
| `"media dei 4 bersagli" / "media: <method> (<g>)" (d3_e2.py)` | mean of the 4 targets: target labels in d3_e2_delta.csv, kept as data |
| `"non applicabile"` | not applicable (status value in realy_na.json, kept as data) |
| `"nostro (paper)"` | ours (paper) (competitor group label) |
| `"nostro, 4 letture (2 semi x cal./non cal.)"` | ours, 4 readings (2 seeds x cal./not cal.) (label) |
| `"regione GNM" / "regione FLAME" / "Chamfer pura in mm"` | GNM region / FLAME region / pure Chamfer in mm: region and label values in csv files, kept as data |
| `"riferimento: paper s1234" etc.` | reference: ... (model labels in metrics.csv, compared) |
| `"righe non finite" / "mesh fallite" / "ripieghi del detector"` | non-finite rows / failed meshes / detector fallbacks: unresolved reasons written in the non_risolto csv column, kept as data |
| `"senza crop" / "col crop" / "righe col crop" / "all_cross, righe col crop" / "media 15 coppie" / "media crop 5 coppie" / "media 20 senza crop" / "media 5 stessa topologia" / "col crop - senza crop" / "media"` | without crop / with crop / rows with crop / all_cross, rows with crop / mean of 15 pairs / mean of 5 crop pairs / mean of 20 without crop / mean of 5 same topology / with crop - without crop / mean: group, set and quantity values in csv files, kept as data |
| `"senza crop" / "righe col crop" / "con <t>"` | without crop / rows with crop / with <t> (row group labels, data values) |
| `"senza crop, senza noisy" / "con noisy" / "con <t>" / "tutte"` | without crop, without noisy / with noisy / with <t> / all: group values in csv files, kept as data |
| `"si" / "no" / "non risolto" (d3_e2.py readings)` | yes / no / unresolved: values in readings.json, kept as data |
| `"stimati - esatti"` | estimated - exact (delta type, data value) |
| `"tau per immagine, dP" / "delta tau d_P - ..." / "esito (REGOLE sez. 4)"` | tau per image / delta tau / outcome (REGOLE sec. 4) (quantity labels in metrics.csv, compared) |
| `"tutte (json ufficiale)"` | all (official json) (block value in official.csv) |
| `"| metodo" (cd_tex.py)` | method: table-header prefix parsed from results.md, kept |
| `(secondario)` | "(secondary)": marker in the comparison labels, tested with "secondario" in lab to suppress the verdict of secondary comparisons (experiments/point_variants/dgcnn/dg_report.py) |
| `5 varianti senza crop` | "5 no-crop variants": value of the variant column for the cross-discretization bench, used as a key (experiments/invariance_vs_steps/ivs.py) |
| `56_calibration_procedura_letterale` | template of the 56 calibration subjects, literal procedure (json key) |
| `<braccio>` | placeholder: arm (model seed) |
| `<chiave>` | <key> (path placeholder) |
| `<colonna>` | placeholder: column |
| `<distanza>` | <distance> (column-name placeholder) |
| `<dominio>` | placeholder: domain |
| `<evidenza>` | placeholder: the evidence folder (experiments/runs/evidence/ava256_conf) |
| `<insieme>` | placeholder: set |
| `<mesh canoniche>` | <canonical meshes> (CLI placeholder) |
| `<metodo>` | placeholder: method |
| `<modello>` | placeholder: model |
| `<nodo>` | <node> (CLI placeholder) |
| `<passo>` | placeholder: step |
| `<percorso>` | placeholder: path |
| `<regione>` | <region> (path placeholder) |
| `<seme>` | <seed> (path placeholder) |
| `<set>: unificata ricalcolata vs disco, max |diff| dopo /max` | translated in the code (keys of the checks block of gt.json); gt.json files generated before keep the original key |
| `<topologia>` | placeholder: topology |
| `ARM_LABEL / BL_LABEL in zs_summarize.py, ": variante - base"` | arm labels; "variant - base" comparison name (compared against paired.csv and with "variante" in c) |
| `B_LABEL in d3_stats.py ("GNM (visto) vB, mesh d'identita' SR", ...)` | GNM (seen) vB, identity mesh SR: column labels matching bp_paired labels, kept as data |
| `CLABEL in pr_noise.py ("landmark esatti", "rilevatore (insightface 1k3d68 su render)") and the plug-in labels/family built from it` | exact landmarks / detector (...): labels stored in fm_plugin.json and csv files, kept as data |
| `CODICE_CONGELATO` | "frozen code": placeholder that replaces the path of the frozen code copy in the compared launch.txt (experiments/backbone_ablation/test_compact_launch.sh) |
| `DIAGNOSI/ORACOLO` | "DIAGNOSIS/ORACLE": value of LAB, written in the etichetta column of every CSV and in the report headers (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `D_salvate_max_abs` | maximum absolute difference against the saved distances (experiments/fit_standard/std_read.py) |
| `E|registrazioni` | registrations of set E (json key) |
| `FLAME 2023 fit vB, identity mesh (FR sui fit)` | FLAME 2023 fit vB, identity mesh (FR on the fits): method label written by experiments/mm_agreement/ma.py |
| `FORMA avanti / FORMA dietro / pari` | FORMA ahead / FORMA behind / tie (verdict values, compared) |
| `GNM fit vB, identity mesh (FR sui fit)` | GNM fit vB, identity mesh (FR on the fits): method label written by experiments/mm_agreement/ma.py |
| `GT di calibrazione` | README section "Calibration GT" |
| `ICP + Chamfer in mm / NICP su template in mm / NICP per coppia (cs) / NICP per coppia in mm / NICP per coppia, modo cs / ICP + Chamfer (cs)` | baseline labels "ICP + Chamfer in mm" / "NICP on template in mm" / "per-pair NICP (cs)" / "per-pair NICP in mm" / "per-pair NICP, cs mode" / "ICP + Chamfer (cs)": values of the baseline column of factorized_paired.csv, matched by fact_summary.py |
| `IN-DOMAIN / vicino / zero-shot` | contamination labels: in-domain / near / zero-shot (values, compared) |
| `IPD: 63 mm / IPD della media` | "IPD: 63 mm / IPD of the mean": alternative value of unit_source (v3_work/canonical_gt/gt.py) |
| `LABEL (bp_paired*.py) values, e.g. "GNM (visto), coefficienti", "mesh d'identita' FR"` | GNM (seen), coefficients / identity mesh FR: baseline labels written to and read back from paired.csv, kept as data |
| `LABEL / FAMILY in pr_common.py, CLABEL in pr_eval.py (e.g. "NoW originale (Procrustes + ICP con scala)", "protocolli della comunita'")` | protocol labels and family stored in fm_plugin.json and in the csv metodo column, kept as data |
| `LABEL / VARIANT_LABEL / FAMILY values in gp_common.py (e.g. "DINOv2 ViT-S/14 su render", "percettivo su render")` | labels and families written to fm_plugin.json and read by fm_eval.py into the csv files, kept as data |
| `LABEL in ri.py ("NICP per coppia in mm", "NoW metrical (rilevatore)")` | pairwise NICP in mm, NoW metrical (detector) (labels in csv, keys in paper_tables.py) |
| `LODO pearson <domain>, LODO pearson media` | leave-one-domain-out Pearson on the held-out domain / mean over the 3 domains: grandezza values of ridge.csv, read by the report (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `Licenza` | README section "Licence" |
| `Limiti dichiarati` | section "Declared limitations" of rumore_landmark/results.md |
| `MARK (pr_noise.py) "<!-- da qui in giu': scritto a mano, conservato da pr_noise.py results -->"` | from here down: written by hand, preserved by pr_noise.py results; marker searched in the existing results.md, kept |
| `MARK = "<!-- da qui in giu': scritto a mano, conservato da ri.py results -->"` | marker "from here down: written by hand, kept by ri.py results" (searched in results.md, not translated) |
| `P|registrazioni` | registrations of set P (json key) |
| `P|registrazioni_vs_salvate` | registrations of set P against the saved ones (json key) |
| `REF_LABEL "BFM+ICT+GNM (10^5), e108", CHAMFER_LABEL "Chamfer eval" (comp_summarize.py)` | kept unchanged: comparison names built from them seed the bootstrap ("same name -> same seed") |
| `R_dominio_256_vs_frame_json_max_abs` | domain rotation of the 256 template against frame.json, max abs (json key) |
| `Rigid ICP (estimated size della composition)` | Rigid ICP (estimated size of the composition): method key of supp_fill/S6_compmech/results.json |
| `SAME / OTHER labels in ma.py ("mesh d'identita' (FR sui fit)", "taglia stimata + k ICP cs", "NICP per coppia, mm")` | identity mesh (FR on the fits), estimated size + k ICP cs, pairwise NICP, mm (method labels in csv) |
| `S_fit/S_vero mediana` | median S_fit / S_true: grandezza value in shrink.csv, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_fit~S_vero intercetta OLS mm` | OLS intercept of S_fit on S_true, mm: grandezza value in shrink.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_fit~S_vero pendenza OLS` | OLS slope of S_fit on S_true: grandezza value in shrink.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_mediana_mm` | median size S in mm (json key) |
| `S_pred/S_vero mediana, S_pred~S_vero pendenza OLS, rapporto RMS dS_pred/dS (coppie)` | median S_pred/S_true, OLS slope S_pred on S_true, RMS ratio dS_pred/dS over the pairs: grandezza values of size.csv and ridge.csv, matched against mm_agreement/size.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `S_vs_ma_fits_max_abs, k1_vs_comp_kcan_1, sostituzione_tutte_vs_osservato_max_abs` | controls.json keys: S vs ma_fits, k = 1 reading vs composition, all terms substituted vs observed (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `Single FR - solo taglia vera` | Single FR minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `TESI` | "claim": braccio value of the row with the overall verdict (experiments/backbone_ablation/bb_delta.py) |
| `ULRSSM plug-in labels in ulr_eval.py ("per coppia, mm", "via template, GT FR", "(non dichiarata)", "corrispondenza densa imparata")` | per pair, mm / via template, GT FR / (undeclared) / learned dense correspondence: labels and family stored in fm_plugin.json and csv files (also matched in conf_collaudo.py), kept as data |
| `Z_non_finiti / Z_mediana_abs` | number of non-finite embeddings / median |dZ| (output keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `[v3] RESUME from ...: epoch N dal batch N, passo N` | "[v3] RESUME from ...: epoch N from batch N, step N": resume line of the trainer, matched by the smoke and resume tests (train_v3.py) |
| `[v3] checkpoint di ripresa: epoca N, batch N, passo N` | "[v3] resume checkpoint: epoch N, batch N, step N": log line checked by slurm/test_resume.sbatch (train_v3.py) |
| `[v3] passo N: ... (x s/passo)` | "[v3] step N: ... (x s/step)": trainer log line parsed by gpu_producer.RateCtl, experiments/gpu_pipeline and tests (v3_work/trainer/train_v3.py) |
| `_qui` | "here": merge suffix for the values recomputed in this script (valore_qui, lo_qui, hi_qui) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `a_muro, sommato (cc_ext.py)` | wall-clock, summed (cost-model keys) |
| `a_muro_10k_s (proiezione del campione / misura salvata)` | wall clock at 10k in s (projection of the sample / saved measurement): json key of cost_e2e_std/results.json |
| `a_muro_s / mesh_a_muro_s / passo1_a_muro_s` | wall-clock seconds: total / of the per-mesh pool / of dn step 1 (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `accordo_forma_vs_mm_agreement` | "FORMA agreement vs mm_agreement": factorized_s1234 d_F cal. against posthoc/mm_agreement (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `accordo_su` | agreement on (experiments/guided_fit/G1_*.json) |
| `aggregate names in ct_eval.py ("trasferiti", "pavimento nativo-autotrasferito", "non visti:<encoder>", "S3 non visti da nessuno") and delta references ("icp: stesso delta", "media dei due same-template")` | transferred / native vs self-transfer floor / unseen by <encoder> / S3 unseen by any / icp: same delta / mean of the two same-template: values in invariance.csv and deltas.csv read by ct_report.py, kept as data |
| `allineamento` | alignment: key of the run fingerprint compared on resume (experiments/guided_fit/gf_opt.py) |
| `alto` | top block of supp:tab:compmech (json key, supp_fill/S6_compmech/results.json) |
| `altri_steps` | other steps: check of the self-test (experiments/guided_fit/G1*_selftest.json) |
| `altro_lam` | other lambda: check of the self-test (experiments/guided_fit/G1*_selftest.json) |
| `altro_modello` | "other model": dummy domain key in the frames-JSON hook test (v3_work/mm/selftest.py) |
| `analisi` | analysis |
| `ancora` | anchor capture (json key) |
| `architettura` | architecture (json key, supp_fill/S47_retrieve_ext) |
| `assente` | missing (csv column) |
| `atomi_mediana, modo` | median atoms, mode (json keys) |
| `ava256-confermativo-calibrazione-2026-10-11:` | hash salt of the split ("ava256-confirmatory-calibration") |
| `avvio` | startup: imports and model loading, timed part before the per-mesh loop (experiments/point_variants/dgcnn/e2e.py) |
| `avvio_s / tabella_scala_s` | seconds of the one-off startup / of writing the scale table (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `basso` | bottom block of supp:tab:compmech (json key, supp_fill/S6_compmech/results.json) |
| `beta_vs_rv_ext_max_abs / fallite_in_rv_ext` | max |diff| of betas vs rv_ext fits / fits failed in rv_ext (famos check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `bordo` | edge |
| `braccio` | arm of an experiment (column / key) |
| `braccio <ref>` | "arm <ref>": baseline label of the dual-rule rows in factorized_paired.csv (fact_paired.py, fact_summary.py) |
| `c_cal_nel_plateau` | c_cal_in_plateau |
| `c_cal_su_oracolo` | c_cal_over_oracle |
| `c_oracolo - sintetico, taglia_vera - sintetico, entrambe - sintetico` | variant minus synthetic: grandezza values of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `c_oracolo, oracolo_al_bordo, c_cal_su_oracolo, c_cal_nel_plateau, calibrata, bordo` | oracle c, oracle at the border, calibrated c over oracle, calibrated c in the plateau, calibrated, border (csv columns and dict keys) |
| `c_per_dominio` | c per domain (key) |
| `c_sintetica, rapporto_c_oracolo_su_sintetica, fattore, fattore_max_spearman, fattore_min_mdae` | synthetic c, oracle c over synthetic c, grid factor, factor at the Spearman maximum, factor at the MdAE minimum: columns of c_oracle.csv / cmax.csv / spearman.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `calcolata` | computed (json key, experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.py) |
| `calcolato` | computed |
| `calcolo` | "computation": key of the convergence records of the guided-fit runs (experiments/guided_fit/G1_*.json) |
| `campione` | sample (json key, cost_e2e_std/std_summary.py and emb_dim/ed2.py) |
| `canonica` | canonical (reading key) |
| `caricamento_area` | phase: loading plus area computation (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `caso` | chance level (csv column of ed2_probe.csv and json key of ed2_probe.json) |
| `catena_ava_max_abs_Z_congelati` | "chain, Ava, frozen Z": max |Z| of the frozen Ava-256 embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catena_ava_max_abs_dZ` | "chain, Ava": max |dZ| of the sf_embed.py chain against the frozen Ava-256 embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catena_heldout_max_abs_dZ` | "chain, held-out": max |dZ| of the sf_embed.py chain against the existing held-out embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catture` | captures (json key, ident_external/ie.py) |
| `celle` | cells |
| `celle_fuori_pool` | cells outside the pool: key of the delta JSON summary (experiments/runs/ablation_loss/abl_eval.py) |
| `celle_open` | printed and recomputed time cells of FORMA-Open (json key, supp_fill/S47_retrieve_ext) |
| `check keys in cc.py (e.g. nan_qui_e_nella_matrice, nan_solo_qui, fallite, render_uguali_a_pr_noise, fallback_uguali, tolleranza_Z, entro_tolleranza, Z_vs_collaudo_L40S, Z_vs_sviluppo_A100, *_convergenti, *_chiamate, bk32_ripieghi_fp64, bk32_guardia_tf32)` | NaN here and in the matrix, NaN only here, failed, renders equal to pr_noise, fallback equal, Z tolerance, within tolerance, Z vs L40S acceptance test, Z vs A100 development, converging, calls, fp64 fallbacks, TF32 guard: json keys, kept |
| `check_Z_vs_matrice` | check of Z against the matrix (json key) |
| `checks keys in dev_fs_summarize.py and zs_arcface_vs_scale.py ("... del breakdown contro ...", "distanze dagli embedding contro ...")` | json keys describing a check: "breakdown GT against matrix", "distances from the embeddings against latent_distance of the pair_metrics" (not translated) |
| `chi` | "who": method column of shares.csv, shrink.csv and predict.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `classe_delta` | class of the delta (equivalent / different / undecided), from bb_delta.verdict (experiments/backbone_ablation/cpu/partA_stats.py) |
| `cloni (folder name)` | clones |
| `codice` | "code": fingerprint key holding the SHA of the code (experiments/guided_fit/gf_opt.py) |
| `colonna` | column (column / key) |
| `colonna, colonna_a, colonna_b` | column, column a, column b (csv columns: method identifiers) |
| `colonna_b` | column b (csv column) |
| `columns of ei.py metrics.csv / deltas.csv (colonna, metodo, famiglia, nostro, metrica, valore, n_scansioni, n_soggetti, n_coppie, n_coppie_stessa_persona, coppie_non_finite, repliche, seme, nostro_etichetta, concorrente, concorrente_etichetta, verso)` | column, method, family, ours, metric, value, number of scans / subjects / pairs / same-person pairs, non-finite pairs, replicates, seed, ours label, competitor, competitor label, direction (values of verso, e.g. "positivo = il nostro meglio" = positive = ours better, kept) |
| `competitors_stessa_quantita` | competitors measuring the same quantity: key (experiments/runs/evidence/posthoc/mm_agreement/controls.json) |
| `con` | with (column of posthoc/famos_size/size.csv: value with size; read by the code) |
| `con noisy` | with noisy (group value; also built at run time as "con {variant}", so it is not renamed) |
| `concorrente` | competitor (column / key) |
| `cond keys in e1_summarize.py ("(a) Delta >= +0.05 e IC > 0", "(b) dev FaceScape stessa direzione", "(c) FaceVerse rank-1 non inferiore (IC > -0.05)", "(d) Delta oltre il pavimento del rumore", "(e) secondo seme C3F s2 - C2F s2 > 0")` | (a) Delta >= +0.05 and CI > 0 / (b) dev FaceScape same direction / (c) FaceVerse rank-1 not inferior / (d) Delta beyond the noise floor / (e) second seed C3F s2 - C2F s2 > 0: dict keys, kept |
| `configurazioni` | configurations (json key, cost_e2e/fit_profile.py) |
| `confronti` | comparisons |
| `confronto` | comparison (value of the righe column in mm_agreement) |
| `confronto, ruolo` | comparison, role (csv columns) |
| `congelato` | frozen (word required in the title of the frozen protocol) |
| `contaminazione` | contamination (column / key) |
| `contro` | against (column) |
| `controlli` | "checks": dictionary of the pre-write checks (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `controlli / controlli_audit / controlli_ok / controlli_eval` | checks / checks of the internal review / checks passed / evaluation checks (keys and file names) |
| `controllo` | check |
| `controllo / valore / atteso` | "check" / "value" / "expected": column names of results_controls.csv (v3_work/trainer/tools/ablation_summary.py) |
| `controllo, valore, atteso` | check, value, expected (csv columns of controls.csv) |
| `controllo_coppie` | pair check: matrices against fact_paired.distances, json key (experiments/point_variants/dgcnn/e2e.py) |
| `controllo_latenti` | check of the latents (json key) |
| `controllo_retrieve_ext` | check against supp:tab:retrieve_ext (json key) |
| `controllo_rv_rv_ava` | check against retrieve_verify and ava_gallery (json key) |
| `copertura` | coverage |
| `copertura_area` | area coverage (key) |
| `coppia` | pair |
| `coppia,totale_cpu,tutti` | row key of sintesi.csv: pair, total CPU, all (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `coppia_isolata.csv, scala_ext.csv` | isolated pair, scale extension (output file names) |
| `coppie` | pairs |
| `coppie_a_muro_s` | wall-clock seconds of the pair phase, json key (experiments/point_variants/dgcnn/e2e.py) |
| `coppie_come` | how the pairs were measured (json key, cost_e2e) |
| `coppie_core_s` | pairs core-seconds, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `coppie_ordered` | ordered pairs (json key) |
| `coppie_s / coppie_come / coppie_ordinate / coppie_thread / coppie_dP` | pairs: seconds / how measured / number of ordered pairs / threads used / number of pairs for d_P (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `cor` | oracle c: reading name in the column names <model>|pred|cor, <model>|vera|cor (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `core_s_mesh / per_mesh_s / mesh_s / fasi_s` | summed per-mesh core-seconds / per-mesh stats / projected per-mesh seconds / per-phase stats (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `costante_effettiva` | effective constant (json key) |
| `costante_usata` | constant used (json key) |
| `cpu_fissate` | pinned CPUs, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `crash di prova al passo N` | "test crash at step N": RuntimeError message grepped by the smoke tests (train_v3.py) |
| `cuda_disponibile` | CUDA available, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `dF_cal_ricostruita_vs_form_cal, rho_cal_vs_form_cal_stesse_repliche` | rebuilt calibrated d_F vs form_cal, calibrated rho vs form_cal on the same replicates (keys of controls.json) |
| `dP_gt_vs_gt_sr_max_abs, identita_FR2_rel_max, identita_FR2_rel_mediana, identita_FR2_max_abs, quota_forma_mediana, FR_gt_mediana_mm` | controls.json keys: GT d_P vs gt_sr, FR^2 identity residual (relative max / relative median / absolute max), median shape share, median GT FR in mm (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `dP_unita_u_max_abs / dP_unita_u_max_rel / dP_unita_u_mediana_rif` | d_P in units of u: max abs / max rel deviation / reference median (zdiff keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `dS_vera` | "true dS": gt value of spearman.csv for the per-pair Spearman against |true dS| (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `d_F non cal.` | d_F not calibrated (c = 1); method label kept in fm_eval.METHODS and csv |
| `d_P,fit/d_SR mediana` | per-pair median of d_P,fit / d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py and decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `d_P,fit/d_SR rapporto delle mediane` | ratio of the medians d_P,fit / d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py and decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `d_P,fit/d_SR ratio delle mediane` | d_P of the fit over d_SR, ratio of the medians: row label (posthoc/composition_mech/shrink.csv) |
| `d_P,fit~d_SR pendenza per l'origine` | slope through the origin of d_P,fit on d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `definizioni` | definitions (json key; holds the module docstring or the definitions of the columns) |
| `delta_diverse_stessa, spearman_diverse, spearman_stessa, auc_tutti, rank1_tutti` | delta different - same discretization, Spearman at different / same discretization, AUC / rank-1 over all: metric names in the rows csv (experiments/invariance_vs_steps/ivs.py) |
| `descrizione` | description of the input (csv column, emb_dim/ed2_probe.csv) |
| `dichiarata (v3_work/mm, frame.mm_per_unit)` | "declared (v3_work/mm, frame.mm_per_unit)": unit_source of BFM 2019 in the stream targets (v3_work/stream/targets.py) |
| `diretta / diretta_alpha / composta / k1` | direct reading / direct reading x alpha / composed reading / composition with k = 1: column suffixes such as gnm|diretta in agreement.csv and paired.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `distacco Single FR - <variant>` | gap from Single FR for the variant (positive = FORMA worse): grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `distanza` | distance |
| `distanze_mm_mediana` | median ICP distance in mm (json key, cost_comparison_ext/e2e_synth) |
| `distanze_mm_mediana / distanze_non_finite` | median ICP distance in mm / number of non-finite distances, json keys (experiments/point_variants/dgcnn/e2e.py) |
| `distanze_non_finite` | number of non-finite distances (json key) |
| `distinte` | distinct |
| `diverse / stessa (and diverse_lo, stessa_hi, n_stessa, stessa_media5, ... columns), pooled / celle, media_20_ordinate_senza_crop, media_5_stessa_topologia, senza_crop` | different / same, pooled / cells, mean of 20 ordered without crop, mean of 5 same topology, without crop: csv columns and values in cd_eval.py, kept as data |
| `divisione` | split index of the cross-validation (csv column, emb_dim/ed2_pca_equiv.csv) |
| `dominio` | domain (identifier, csv column) |
| `dominio_R` | domain of the rotation R (key) |
| `dopo` | "after": default --tag of xtemplate.py artifacts (file name artifacts_dopo.json) |
| `dove_coppie_mediana` | pairs at the median of the deviation (experiments/guided_fit/G1_*.json) |
| `dove_deviazione_mediana` | median deviation (experiments/guided_fit/G1_*.json) |
| `dove_n_coppie` | number of pairs (experiments/guided_fit/G1_*.json) |
| `down8k_meno_altre` | down8k minus the others (csv column) |
| `e2e_synth` | default output directory name of the synthetic run (experiments/point_variants/dgcnn/e2e.py) |
| `e_data_finale_vs_vb` | final data term against vB (experiments/guided_fit/G1_*.json) |
| `ed` | not a word: index letters of an np.einsum subscript "kvd,ed->kve" (experiments/guided_fit/gf_opt.py) |
| `equivalente, diverso oltre il margine, non conclusivo` | equivalent, different beyond the margin, inconclusive: per-cell verdict values (experiments/backbone_ablation/bb_delta.py) |
| `equivalenti` | "equivalent" (plural): text in the per_seme csv value "k/n equivalenti" (experiments/backbone_ablation/bb_delta.py) |
| `errore` | error (json key: check not available) |
| `esistente, riga` | existing, row (keys of check tables) |
| `esistente|flame2023|d_P,fit/d_SR rapporto delle mediane` | existing row, FLAME 2023 fit: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esistente|gnm|d_P,fit/d_SR rapporto delle mediane` | existing row, GNM fit: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esistente|icp|d_P,fit/d_SR rapporto delle mediane` | existing row, rigid ICP: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esiti, esito` | outcomes, outcome (variable and csv column); values "confermata" / "non confermata" / "non risolta" / "non calcolata (collaudo)" = confirmed / not confirmed / unresolved / not computed (acceptance test), kept as data (they appear in the shipped rules.csv) |
| `esito` | outcome (csv column) |
| `estrapolazione` | "extrapolation": key of the convergence records (experiments/guided_fit/G1_*.json) |
| `estratte` | "drawn": value of the log_a field in test_loss_arms.json when scales were drawn (experiments/runs/ablation_loss/test_loss_arms.py) |
| `estrazione` | sampling rule (json key) |
| `fa.py` | the fit-audit script experiments/fit_audit/fa.py (file name) |
| `fallite` | failed |
| `fallite_campione` | failed meshes of the sample (json key) |
| `falliti` | failed (experiments/guided_fit/pilot_ids.json) |
| `fcal.py labels (FAMS, BASE, label: "WCCN (u sbiancata), d'", "d_F ricomposta: taglia + u WCCN", "controllo: d_F con u non cal., ...", "nostro <s>, <lab>", "... default (non cal.)", "... configurazione scelta su FaMoS TRAIN (...)"), MARK "<!-- da qui in giu': scritto a mano, conservato da fcal.py eval -->", "verso"` | whitened u / recomposed d_F: size + WCCN u / check: d_F with uncal. u / ours / default (uncal.) / configuration chosen on FaMoS TRAIN: method labels written to metrics.csv and deltas.csv, marker searched in the existing results.md: kept as data |
| `fd.py verdicts ("SUPPORTATA" / "NON SUPPORTATA" / "PARZIALE"), FACTORS labels, LABEL["oracle|cs"], grandezza values ("numeratore (con taglia - senza)", "denominatore (concorrente - nostro)", "f = quota della taglia") and json keys (verdetto, spiega_il_divario, interazioni_AUC, delta_AUC_basso, tagli, scansioni, coppie_stessa_persona, quasi_neutro, soggetti_con_coppie, controllo_metriche_globali_max_abs)` | SUPPORTED / NOT SUPPORTED / PARTIAL, factor labels, oracle size label, numerator (with size - without) / denominator (competitor - ours) / f = share of the size, verdict / explains the gap / AUC interactions / low AUC delta / cuts / scans / same-person pairs / almost neutral / subjects with pairs: values compared in the code or stored in csv and json files, kept |
| `finite_stessa_identita_10_coppie` | finite entries on the same-identity pairs of the 10 variant pairs (json key, supp_fill/S32_xdisc) |
| `fm_eval.py LADDER step labels ("1. togliere la taglia ...", "1b. togliere la taglia per coppia ...", "2. deformazione non rigida per coppia ...", "2b. idem in mm ...", "3. per mesh contro per coppia ...", "4. fit 3DMM vB per mesh ...", "5. nostro ...") and roles principale / secondario` | alignment-ladder comparison labels (confronto column of deltas.csv, read by gt_alignment_sensitivity): 1 remove the size, 1b remove the size per pair, 2 per-pair non-rigid deformation, 2b same in mm, 3 per mesh versus per pair, 4 per-mesh vB 3DMM fit, 5 ours; roles main / secondary; kept |
| `fm_eval.py METHODS labels (metodo column of spearman.csv, e.g. "factorized s1234, d_F non cal.", "NICP su template in mm", "NICP per coppia in mm", "taglia oracolo (S di FR)", "taglia stimata dalla mesh (non oracolo)", "mesh d'identita' FR/SR", "coefficienti", "composizione S_B + k d_P", "GNM (visto)") and families (nostri, geometrici, fit 3DMM, percettivi, spettrali, reti 3D, riferimenti)` | method labels written to the shipped spearman.csv and matched by other scripts: "factorized s1234, non-calibrated d_F", "NICP on template in mm", "per-pair NICP in mm", "oracle size (S of FR)", "size estimated from the mesh (not oracle)", "identity mesh FR/SR", "coefficients", "composition S_B + k d_P", "GNM (seen)"; families ours, geometric, 3DMM fit, perceptual, spectral, 3D networks, references; kept |
| `fm_eval.py T1 labels "righe col crop", "media 20 senza crop", "media 5 stessa topologia", "ICP + Chamfer in mm", "NICP per coppia (cs)", "taglia stimata", "taglia oracolo"` | labels of the earlier T1 csv files compared in the reproduction checks (rows with the crop, mean 20 without crop, mean 5 same topology, per-pair NICP, estimated size, oracle size); kept |
| `fm_eval.py insieme_righe / perturbazione values (nocrop, crop, all_cross, con_perturbazione, coppia_topologie, stessa_topologia, coppia_ordinata, media_20_ordinate_senza_crop, media_5_stessa_topologia, tutte, senza_crop, tutti) and tipo values (vs_nostro, scala_allineamento, migliore_vs_migliore), kind values dichiarata / non dichiarata` | row-set and perturbation values (with perturbation, topology pair, same topology, ordered pair, mean of the 20 ordered without crop, mean of the 5 same topology, all, without crop), delta types (vs ours, alignment ladder, best vs best), declared / undeclared; kept |
| `fonte` | source, as file:line (column / key) |
| `fonte / spostamento_max_vista / tipi / frac_valide / tentativi_medi / size_mask_tutte / s_per_vista / diversi` | "source" / "max view displacement" / "kinds" / "valid fraction" / "mean attempts" / "size_mask all" / "s per view" / "different": keys of the info dicts in the selftest JSON (v3_work/mm_aug/selftest.py) |
| `fonte_famos` | source of the FaMoS time (json key) |
| `fonte_ic_hi` | "source CI high": upper CI bound in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_ic_lo` | "source CI low": lower CI bound in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_max_abs` | "source max abs": max absolute difference against full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_rho` | "source rho": Spearman rho of the same cell in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_sintetiche` | source of the time on the synthetic meshes (json key) |
| `fonte_verifica` | source of the verification time (json key) |
| `fonte_viste, riga_producer, fonte_producer` | source of the views, producer log line, source of the producer line (keys) |
| `fonti` | sources |
| `fonti=` | "sources=": stream source preset or domain list, key=value field of the massive.log / node.log start lines (v3_work/stream/slurm/massive.sbatch, massive_node.sh) |
| `forma_vs_paper` | FORMA rows against the paper (json key) |
| `forme_equal` | whether the state_dict shapes are equal (json key) |
| `fr_canonica_vs_supp_mm_mdae` | canonical FR of the fits against supp:tab:mm, MdAE (json key) |
| `fr_vs_blocco_max_abs / comp_vs_blocco_max_abs` | max |diff| of FR / composite, isolated loop vs block computation (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `fr_vs_ma_fits_max_abs / comp_vs_ma_fits_max_abs / mesh_controllate` | max |diff| of FR / composite vs ma_fits.canonical; number of meshes checked (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `fra_i_primi_fotogrammi_E12` | among the first frames of E12 (json key) |
| `fra_le_salvate` | among the saved ones (json key) |
| `fraction_coppie` | fraction of pairs verified (json key part) |
| `frazione_neg, k_x_valore, k_x_lo, k_x_hi` | fraction of negative values, k x value / lower / upper CI bound: csv columns (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `fs_eval.py csv values and columns (tipo values nostro / nostro_k0 / nostro_base / concorrente, contro values migliore / tutte, k_sorpasso values nessuno / braccio value entrambi, columns braccio, contro, famiglia_migliore, rho_nostro, rho_contro, sopra_a_k, stabile_dopo, sd_estrazioni, estrazioni, righe_test_media, soggetti_test, scelta, repliche_non_finite) and MARK "<!-- da qui in giu': scritto a mano, conservato da fs_eval.py results -->"` | ours / ours k0 / non-adapted ours / competitor, best / all, none, both, arm, against, best family, overtaking k, above at k, stable after, sd across draws, draws, mean test rows, test subjects, choice, non-finite replicates: values and columns of the shipped few_shot csv files, kept |
| `geodetiche, "lettura+taglia", "fps+pesi"` | geodesics, read+size, fps+weights: stage names stored in npz files and compared, kept as data |
| `gl` | degrees of freedom (experiments/backbone_ablation/cpu/partA_stats.py) |
| `grandezza` | "quantity": name column of shares.csv, shrink.csv and predict.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `griglia, calibrata, oracolo, bordo` | grid, calibrated, oracle, border (dict keys and csv tipo values) |
| `griglia_nella_banda` | grid values inside the band (json key, k_sensitivity/ks.py) |
| `griglia_nella_banda_tutta_favorevole` | all grid values inside the band favourable (json key) |
| `gw_percettivi` | Gromov-Wasserstein and perceptual metrics |
| `ha.py` | posthoc/human_agreement/ha.py, the analysis of the human-study agreement (module name) |
| `holm_soglia_<seed>, holm_rifiuta_<seed>` | Holm threshold / Holm rejects (csv columns) |
| `ibrido` | hybrid (value of the tipo column of retrieve_verify/metrics.csv: encoder shortlist re-ranked by the verifier) |
| `ic90_lo / ic90_hi` | bounds of the 90% CI (experiments/backbone_ablation/cpu/partA_stats.py) |
| `ic_hi` | upper bound of the 95% confidence interval (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `ic_lo` | lower bound of the 95% confidence interval (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `ic_lo, ic_hi` | lower / upper bound of the confidence interval (csv columns) |
| `icp_campione_nocrop_g_axioms` | the same count read from g_axioms.csv (json key, axioms_ext.py) |
| `icp_campione_nocrop_violazioni` | violations of ICP on the sampled nocrop triples (json key, axioms_ext.py) |
| `icp_completo_ricomposto_vs_scala_ext_rel` | relative difference of the recomposed full ICP time against scala_ext (json key) |
| `icp_non_finite_fuori_diagonale` | non-finite off-diagonal ICP entries (json key) |
| `icp_s_per_coppia` | ICP seconds per pair (json key) |
| `identita` | identity |
| `identita'` | identity (argument in pseudo-code) |
| `identita_FR2_max_abs, modello_fr_vs_colonna_max_abs` | maximum gap of the FR^2 identity / of the recomputed model reading (keys) |
| `identita_taglia_e_SR_vere_spearman_fr, accordo_vs_fonti, taglia_vs_fonti, spearman_vs_fonti, problemi` | Spearman FR of the true-size + true-SR identity, agreement / size / Spearman deviations against the sources, failed checks: keys of controls.json (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `ingresso, parametri` | input, parameters (json keys) |
| `insieme` | set, e.g. a subset of rows (column / key) |
| `insieme_righe` | row set (csv column) |
| `intercambiabile, encoder intercambiabile, non dimostrato, non dimostrata` | interchangeable, interchangeable encoder, not shown: per-arm and claim verdict values (experiments/backbone_ablation/bb_delta.py) |
| `intero` | whole (reference value in csv files) |
| `iscrizione` | enrolment |
| `k149_uguale_al_verificatore, k<n>_uguale_a_icp` | "k = whole gallery equals the verifier / ICP": checks.json keys (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `k1_uguale_all_encoder` | "k = 1 equals the encoder": checks.json key (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `k1_uguale_alla_shortlist` | k = 1 equal to the shortlist alone (json key part) |
| `k_canonica_vs_k_json_max_abs, k_can_da_dp_gram_vs_k_json, k_icp_ricalcolato_vs_csv, icp_cs_controllo_vs_fast_npz_max_abs` | controls.json keys: canonical k vs k.json, k_can from the d_P Gram vs k.json, recomputed ICP k vs csv, ICP cs check vs fast.npz (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `k_modello, k_canonica` | k of the model region / k of the canonical region (keys) |
| `keys of fcal.py summary.json and controls (scelte_nostro, scelte_concorrenti, terzili_expr_mm, soggetti, soggetti_tolti, repliche, seme, scansioni, coppie, stessa_persona, repliche_escluse, riferimento, insieme, griglia_*, *_form_ricalcolata_vs_esterna, metriche_di_base_vs_esterna_max_abs)` | choices of ours / of competitors, expr_mm terciles, subjects, removed subjects, replicates, seed, scans, pairs, same person, excluded replicates, reference, set, grid, recomputed form vs external, base metrics vs external: json keys and csv columns, kept |
| `keys of fcal_checks.py output (mediana, quota_sopra_0, disgiunte_meno_NoW_AUC, calib_calib_mediana, riferimento_tutte_le_150, sequenze_disgiunte, bootstrap_calibrazione, ...)` | median, share above 0, disjoint minus NoW AUC, calibration-calibration median, reference on all 150, disjoint sequences, calibration bootstrap: json keys, kept |
| `labels and families in ei.py (OURS / COMPETITORS: "nostro <seed>, d_F non cal.", "NoW metrical (rilevatore)", "ULRSSM faces_xyz per coppia, mm", family "nostro") and MARK "<!-- da qui in giu': scritto a mano, conservato da ei.py eval -->"` | ours <seed>, uncal. d_F / metrical NoW (detector) / per-pair ULRSSM faces_xyz, mm / ours; marker preserved in results.md: values written to the shipped metrics.csv and marker searched in the existing file, kept |
| `latenti_fra_ripetizioni_max_abs` | maximum absolute difference of the latents across repetitions (json key, cost_famos/forma_famos.py) |
| `lettura` | reading (csv column) |
| `li_common.py LABEL ("interazione tardiva, Chamfer su tutti i vertici" / "..., Chamfer sul sottocampione" / "..., OT entropico sul sottocampione") and MODE_LABEL ("ricomposta con S e c' (FR, post hoc)")` | late interaction, Chamfer on all the vertices / on the subsample / entropic OT on the subsample; recomposed with S and c' (FR, post hoc): plug-in labels that end up in the metodo column of the shipped late_interaction/deltas.csv; kept |
| `li_cost.py json keys per_coppia, per_mesh, byte_per_mesh, icp_per_coppia, vettore_per_coppia_N<N>, forward_e_token, sottocampione, vettore` | per pair, per mesh, bytes per mesh, ICP per pair, vector per pair with N meshes, forward and tokens, subsample, vector; kept (keys of costo.json) |
| `li_eval.py "_vettore (d_F cal. / d_P)", " (non dichiarata)", family "interazione tardiva (feature per vertice del nostro encoder)", tipo vs_nostro_vettore, column seme_modello` | vector reference variant (cal. d_F / d_P), "(undeclared)" label suffix, family "late interaction (per-vertex features of our encoder)", delta type vs our vector, model seed; values of pilot_scores.csv and of the plug-in labels (metodo/famiglia of the shipped deltas.csv); kept |
| `lista / n_per_dominio` | "list" (description of the staged mesh list) / meshes per domain (check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `livello` | level (column); per_mesh, per_identita, per_mesh_crop = per mesh, per identity, per mesh with crop |
| `loadavg_fine_misura` | load average at the end of the measurement, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `loadavg_inizio / inizio / loadavg_fine_misura / fine_misura` | load average and timestamp at start / at end of measurement (meta keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `log-line regexes in e1_summarize.py ("[steps] steps executed:", "dopo N steps", "[steps] N blocchi da")` | patterns matched against the log written by v2_work/fastio/train_steps.py ("[steps] N blocchi da" = N blocks of; "steps executed:") and against stop.txt ("dopo N steps" = after N steps); writer and reader use the same strings |
| `loss_primo_ultimo` | first and last loss (experiments/guided_fit/G1_*.json) |
| `loss_std_ultimi100` | standard deviation of the loss over the last 100 steps (experiments/guided_fit/G1_*.json) |
| `loss_ultimo` | last loss (experiments/guided_fit/G1_*.json) |
| `mappa_allineamento` | "alignment map": phase key (canonical alignment of one mesh) in PHASES and in fasi_s (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `matrice_dev, ava256_descrittivo` | development matrix, Ava-256 descriptive (analysis values) |
| `max_del_p95_mm` | "max of the p95 (mm)": column of gt_on_mesh.csv, maximum over meshes of the per-mesh 95th percentile distance (experiments/pervertex/pv_corr.py) |
| `media` | mean (value of the type column in few_shot/spearman.csv and posthoc/famos_size/size.csv; read by the code) |
| `media_rel_validazione` | mean relative curve on the validation domains (json key, emb_dim/ed2.py) |
| `mediana` | median |
| `mediana / z_mediana` | median / median z |
| `mediana_B1` | median of the bound B' (json key part) |
| `mediana_FR_gt_mm, mediana_diretta_mm, n_coppie_k, n_fallite` | median GT FR in mm, median direct reading in mm, number of pairs used for k, failed ICP pairs: alpha.json keys (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `mediana_della_media_mm` | "median of the mean (mm)": column of gt_on_mesh.csv, median over meshes of the per-mesh mean distance of the true points from the surface (experiments/pervertex/pv_corr.py) |
| `mediana_della_mediana_mm` | "median of the median (mm)": column of gt_on_mesh.csv (experiments/pervertex/pv_corr.py) |
| `mediana_forma` | median of the shape term (json key part) |
| `mediana_rapporto` | median of the ratio |d-FR'|/B' (json key part) |
| `mediana_taglia` | median of the size term (json key part) |
| `mediana_taglia_diff` | median of the size-difference term (json key part) |
| `mesh / coppia / blocco (level values) and tutti (group value) in cc.py` | mesh / pair / block, all: csv values, kept as data |
| `meta_campione` | metadata of the sample (json key) |
| `metodo` | method (column / key) |
| `metodo, dominio, metrica, valore, mediana, sottoinsieme, riferimento, ref_fisso, qui` | method, domain, metric, value, median, subset, reference, fixed reference, here: csv columns / values / json keys, kept |
| `metrica` | metric (column) |
| `metrici` | metric patches (value of the set column in now_ranking) |
| `misura` | measure (column) |
| `mm fr tutte` | mm, FR, all cells (json key part of results_gw.json) |
| `mm sr tutte` | mm, SR, all cells (json key part of results_gw.json) |
| `mm_per_unit_controllo` | "mm_per_unit check": relative deviation of mm_per_unit x factor from the raw FR GT unit (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `modello` | model (column / key; also the "model region" reading key) |
| `motivo` | reason (json key) |
| `multiinsieme_uguale_a_icp_same` | "multiset equal to icp_same": checks.json key (experiments/retrieve_verify/rv_ava.py) |
| `n_campioni` | number of samples (json key, emb_dim/ed2.py) |
| `n_candidati` | number of candidates (experiments/guided_fit/pilot_ids.json, written by gf_g0.py) |
| `n_catture` | number of captures (json key) |
| `n_coppie` | number of pairs (key) |
| `n_fuori_condizione` | number of pairs outside the condition (json key) |
| `n_identita` | number of identities (input column of summary_xdisc.csv, experiments/backbone_ablation/cpu/partA_stats.py) |
| `n_mesh` | number of meshes, json key (experiments/point_variants/dgcnn/e2e.py) |
| `n_mesh_campione` | number of meshes of the sample (json key) |
| `n_righe` | number of rows (csv column) |
| `n_righe_nocrop` | "number of nocrop rows" (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `n_righe_nocrop, n_righe_confronto` | number of nocrop rows, number of comparison rows (keys) |
| `n_soggetti` | number of subjects |
| `n_terne` | number of triples (json key) |
| `n_tre_identita` | number of triples of three identities (csv column, g_axioms_ext.csv) |
| `n_violazioni` | number of violating triples (json key and csv column; capabilities/triangle, todo_20261029b/axioms_ext.py) |
| `non_finite_fuori_diagonale` | non-finite off-diagonal entries (json key part) |
| `non_risolto` | unresolved (outcome flag) |
| `non_sotto_HYB_di_0_01` | not below HYB by 0.01 (experiments/guided_fit/G1*_select*.json) |
| `nostro` | ours |
| `nostro / nostri` | ours (column / method-group label in fm_eval.METHODS) |
| `nostro, contro (breakeven.csv columns)` | ours, against |
| `nostro, nostro_gpu, nostro_bk32 (cc.py)` | ours, ours GPU, ours bk32: method keys written in tempi.csv / sintesi.csv / scala.csv, kept as data |
| `nostro_base` | our non-adapted model (key) |
| `nostro_gpu` | ours on GPU (row name in the cost table) |
| `nota` | note (csv column; free-text values kept as data because they appear in shipped csv files) |
| `note_violazioni` | note on where the violations are (json key) |
| `operatori_cpu_prep` | phase: CPU preparation of the operators (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `operatori_cpu_prep / operatori_cpu` | "CPU operators (preparation)" / "CPU operators": dn phase keys in PHASES and fasi_s (experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `oracolo` | "oracle": model-free prefix of the columns oracolo|vera|solo_taglia and oracolo|vera|SR_vera (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `oracolo_al_bordo` | oracle_at_edge |
| `p_braccio_eq_con_una_cell_al_confine` | probability that an arm is equivalent with one cell at the boundary (experiments/backbone_ablation/seedsim.csv) |
| `p_cell_eq_D0` | probability that a cell is equivalent at D0 (experiments/backbone_ablation/seedsim.csv) |
| `p_cell_eq_al_confine` | probability that a cell is equivalent at the boundary (experiments/backbone_ablation/seedsim.csv) |
| `p_congiunta_D0_corr` | joint probability at D0, correlated cells (experiments/backbone_ablation/seedsim.csv) |
| `p_congiunta_D0_indip` | joint probability at D0, independent cells (experiments/backbone_ablation/seedsim.csv) |
| `parametri` | number of parameters per checkpoint (json key) |
| `pari / non conclusivo / diverso` | tie / inconclusive / different: equivalence verdict values of verdict(), compared in equivalence() (experiments/point_variants/dgcnn/dg_report.py) |
| `pari_al_minimo|<column>` | "ties at the minimum": checks.json key, number of queries whose nearest gallery distance is tied (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `passo` | step (column of the full_matrix / conf_eval csv files; values are data) |
| `passo_iniziale_cache` | initial step of the cache (experiments/guided_fit/G1_*.json) |
| `patch / decimata` | "patch" / "decimated": work_topology value in MMSource.describe() (v3_work/stream/sources.py) |
| `per_coppia_media_ms / per_coppia_mediana_ms` | mean / median time per pair in ms, json keys (experiments/point_variants/dgcnn/e2e.py) |
| `per_coppia_s / proiezione_tutte_le_coppie_10k_core_s` | isolated-pair loop: seconds per pair / projection to all pairs at N = 10^4 in core-seconds (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `per_costruzione` | holds by construction (csv column, boolean) |
| `per_mesh_mediana_ms` | median per-mesh time of each phase in ms, json key (experiments/point_variants/dgcnn/e2e.py) |
| `per_seme, n_semi, primaria, conservata, classe_riferimento` | per seed, number of seeds, primary, conserved, class of the reference: csv columns (experiments/backbone_ablation/bb_delta.py) |
| `percettivi` | perceptual metrics (LPIPS, DINOv2, CLIP, DreamSim) |
| `periodico ogni N passi, rigid_robust` | "periodic every N steps, rigid_robust": alignment value stored in the run fingerprint, compared on resume (experiments/guided_fit/gf_opt.py) |
| `perturbazione` | perturbation (csv column) |
| `phase names in cc.py (caricamento, operatori, scrittura_operatori, tabella_scala, lettura_operatori, operatori_da_cache, indici, confronti, chiamata_1_coppia, procrustes, icp_now, distanza, mappe_e_distanza, totale, totale_cpu, totale_gpu, operatori_gpu, ...)` | loading, operators, operator writing, scale table, operator reading, operators from cache, indices, comparisons, one-pair call, ..., distance, maps and distance, total: phase values in csv files (keyword-argument names), kept |
| `phase names in cc_pure.py (caricamento, cornice, trasferimento, centratura, campionamento)` | loading, frame, transfer, centring, sampling: phase values in csv files, kept |
| `pilota (folder name)` | pilot |
| `piu_allineato` | most aligned: name of an alignment variant (experiments/backbone_ablation/bb_compact.py, experiments/full_matrix/fm_eval.py) |
| `posizione` | position (csv column, pervertex/snap/fig_pervertex_pairs.csv) |
| `pred, vera` | predicted size, true size: size tag inside the column names <model>|pred|..., <model>|vera|... and the taglia column of spearman.csv / agreement.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `predizioni_different` | number of predictions that differ (csv column, emb_dim/ed2_pca_equiv.csv) |
| `problemi` | "problems": list of failed checks (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `processi` | number of processes, json key (experiments/point_variants/dgcnn/e2e.py) |
| `proiezione_N1e4` | "projection at N = 10^4": key of timing_<m>.json read for the fit wall-clock projection (experiments/retrieve_verify/rv_ext.py) |
| `proiezione_scala_ext_s` | projected seconds from scala_ext, json key and csv column (experiments/point_variants/dgcnn/e2e.py) |
| `protocolli / nostri / altro` | protocols / ours / other (method family values, data) |
| `provati` | tried (experiments/guided_fit/pilot_ids.json, written by gf_g0.py) |
| `punto` | "point": value of the tipo column of grid_mdae.csv, point estimate at one grid factor (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `qui` | "here": calibration recomputed in this script (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `quota chiusa <variant>` | share of the synthetic gap closed by the variant: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `quota_area` | area share (experiments/guided_fit/G1_*.json) |
| `quota_area_coperta` | covered area share (experiments/guided_fit/G1_*.json) |
| `quota_condizione` | share of pairs that meet the condition (json key, errbound/eb.py) |
| `quota_forma` | share of the shape term (json key part) |
| `quota_insieme` | share of the set (experiments/guided_fit/G1_*.json) |
| `quota_mediana_identita` | median per-identity share (experiments/guided_fit/G1_*.json) |
| `quota_taglia` | share of the size term (json key part) |
| `quota_taglia_diff` | share of the size-difference term (json key part) |
| `quota_tre_identita` | share of triples of three identities (csv column) |
| `quota_varianza_scala` | share of variance due to scale (json key, units_audit/ua.py) |
| `quota_violazioni_con_crop` | share of violating triples with at least one crop (csv column) |
| `quota_violazioni_fra_tre_identita` | share of violating triples among three different identities (csv column) |
| `rapporto` | ratio |
| `rapporto RMS dS_fit / dS` | RMS ratio dS_fit / dS: grandezza value in shrink.csv, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `ref_fisso` | fixed reference (reference name) |
| `ref_fisso / ref_a` | fixed reference topology / reference = topology of the query (values) |
| `regione` | region (column / key) |
| `regione_vertici / ciclo_isolato` | number of region vertices per domain / isolated-pair loop block (check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `registrazione` | "registration": phase key (template ICP + NICP) in PHASES and in the fasi_s output (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `registrazioni_per_query / 149` | "registrations per query / 149": value of the metrica column in metrics.csv, read back as a lookup key (experiments/retrieve_verify/rv.py) |
| `regola` | rule (csv column) |
| `regola_su_factorized_s1234` | "rule on factorized_s1234": check that the pair-selection rule reproduces factorized_s1234 (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `retroproiezione` | backprojection |
| `rho_cal_vs_form_cal_stesse_replicates` | rho of the calibrated reading against form_cal on the same replicates (json key part) |
| `rho_forma, taglia, traslazione` | shape share (rho), size share, translation share of the GT FR^2: grandezza values in shares.csv, read back by tex (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `rho_oracolo` | rho at the oracle c (json key) |
| `rifatte` | recomputed (json key) |
| `riferimento` | reference (column / key) |
| `rifiutato` | "rejected": prefix of the self-test checks, compared by experiments/guided_fit/gf_g1.py (experiments/guided_fit/G1*_selftest.json) |
| `riga` | row |
| `riga, pubblicato, ricalcolato` | row, published, recomputed (keys of the reproduction tables in zs_arcface_vs_scale.py) |
| `righe` | "rows": row-set column/key of agreement.csv (value nocrop) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `righe / riga / n_righe` | rows / row / number of rows |
| `righe_compared` | compared rows (json key) |
| `righe_confrontate, righe_riferimento, righe_nuove_senza_riferimento, n_righe_diversi, n_righe_diverse` | compared rows, reference rows, new rows without reference, number of differing n_rows (keys) |
| `righe_esistenti` | existing rows (json key) |
| `righe_same_variant` | same-variant rows (json key) |
| `righe_same_variant_mask` | same-variant rows inside the mask (json key) |
| `righe_vecchie` | old rows (json key) |
| `ripetizioni` | repetitions (json key) |
| `risultati` | results (json key) |
| `rms_dopo_rigida_regione_mm` | RMS on the region after rigid alignment, mm (json key) |
| `rms_dopo_similarita_regione_mm` | RMS on the region after similarity alignment, mm (json key) |
| `rotazione_rigida_regione_deg` | rotation of the rigid alignment on the region, degrees (json key) |
| `run_esclusi` | excluded runs: key of the delta JSON summary (experiments/runs/ablation_loss/abl_eval.py) |
| `s/passo / steps executed: N (richiesti N) / RESUME from ...: epoch N` | trainer log lines grepped by the smoke: seconds per step / steps executed (requested) / resume from checkpoint at epoch N (experiments/backbone_ablation/smoke_compact.sh) |
| `scala` | scale |
| `scala_allineamento` | scale alignment (delta type) |
| `scarto` | gap |
| `scarto, scarto_semi` | gap / gap between the seeds (columns) |
| `scarto_c` | "c deviation": absolute difference of c from factorized_calibration.csv (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `scarto_pct` | percent deviation of the measurement from the projection, json key and csv column (experiments/point_variants/dgcnn/e2e.py) |
| `scarto_vs_fonte` | difference against the source (json key) |
| `scelto, griglia_bordo, griglia_bordo_max` | chosen lambda, chosen value at the grid boundary: columns of ridge.csv / cmax.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `secondi` | seconds (key) |
| `secondi, riproduzione` | seconds, reproduction (keys of controls.json) |
| `section headers of results.md parsed by ct_tex.py (MD_TAB / MD_SRC: "### Spearman con FR, supporto comune", "### Invarianza (stessa identita' in template diversi), supporto comune", "### Secondaria: patch intera", "Invarianza, patch intera:", "### NoW metrical sulle sue righe", "## 4. Regola di decisione", "### Secondarie post hoc S1 e S3")` | Spearman with FR, common support / invariance (same identity in different templates), common support / secondary: whole patch / invariance, whole patch / metrical NoW on its rows / decision rule / post hoc secondary S1 and S3: prefixes kept in the original language in ct_report.py and ct_tex.py (the rest of each header is translated) |
| `segmento` | "segment": field of the host= lines of node0/node.log matched by the HOST regex (experiments/runs/ablation_loss/cost_probe.py) |
| `seme` | seed (argument name) |
| `seme / semi` | seed / seeds |
| `seme_bootstrap` | bootstrap seed (json key) |
| `seme_replicates` | seed of the replicates (json key) |
| `semi_per_dominio / cpu_seme1_vs_cpu_seme0 / cpu_seme0_vs_gpu` | seed check per domain: CPU seed 1 vs CPU seed 0 / CPU seed 0 vs GPU (output keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `sensibilita_N0` | sensitivity to N0 (json key, cost_famos) |
| `sensibilita_icp_composto_cs_simmetrizzata_prima` | sensitivity: composed ICP on cs, symmetrized first (json key, capabilities/triangle/triangle.py) |
| `senza` | without (column of posthoc/famos_size/size.csv: value without size; read by the code) |
| `senza noisy` | without noisy (group value, see "con noisy") |
| `simmetrizzazione` | symmetrization (json key, capabilities/triangle) |
| `sintetico, c_oracolo, taglia_vera, entrambe` | synthetic c with predicted size, oracle c, true size, both oracle c and true size: variant names (VARIANTS keys), used in the grandezza values of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `soggetti` | subjects |
| `soggetti estratti` | drawn subjects (pseudo-code argument) |
| `soglia` | threshold |
| `soglie` | thresholds (experiments/guided_fit/*.json) |
| `solo` | alone (value of the tipo column of retrieve_verify/metrics.csv: encoder or verifier alone) |
| `solo taglia predetta - solo taglia vera` | predicted size only minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `solo_taglia, SR_vera` | "size only" |S_i - S_j|, "true SR": reading names in the column names (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `somma` | "sum": key of stats() output (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `sottoinsieme` | subset (column) |
| `sottoinsiemi_casuali_56` | random subsets of 56 subjects (json key) |
| `spearman_vs_corsa_congelata_max_abs` | Spearman against the frozen run, max abs (json key) |
| `stabilita'` | "stability": value of the famiglia column for the rank-stability rows of per_seed.csv (experiments/backbone_ablation/cpu/partA_stats.py) |
| `stampate` | printed (json key) |
| `stessa` | same (reading of cross_discretization/cost.csv: same variant; read by cd_tex.py) |
| `stessa_lo` | lower CI bound of the same-variant Spearman (json key) |
| `taglia` | size |
| `taglia / prodotto / forma (terms keys)` | size / product of the sizes / shape: keys of the substitution terms in run (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `taglia predetta + SR vera - sintetico` | predicted size + true SR minus synthetic: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `taglia stimata / taglia oracolo / taglia stimata (non oracolo) / oracolo taglia + ICP cs cal. / taglia stimata + ICP cs cal. / taglia stimata + NICP cs cal. / ... (em. 4, non cal.) / e108 (cieco alla taglia)` | "estimated size" / "oracle size" / "estimated size (not oracle)" / "oracle size + calibrated ICP cs" / "estimated size + calibrated ICP cs" / "estimated size + calibrated NICP cs" / "(amendment 4, uncalibrated)" / "e108 (size-blind)": baseline labels in factorized_paired.csv and fact_summary.py |
| `taglia_vera - solo taglia vera` | true size minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `tempi.csv, sintesi.csv, scala.csv` | times, summary, scale (output file names) |
| `tempi_s` | times in seconds (json key) |
| `template_256_vs_template_npz_max_abs_mm` | template of the 256 against template.npz, max abs, mm (json key) |
| `tempo` | time (json key) |
| `tensori` | number of tensors per checkpoint (json key) |
| `teste` | heads (argument in pseudo-code) |
| `tetto_rank1_uguale_recall|<column>|k<k>` | "ceiling rank-1 equals recall": checks.json key, max deviation between rank-1 under perfect re-ranking and recall@k (experiments/retrieve_verify/rv.py) |
| `tipo` | type (csv column) |
| `topologia` | topology (argument name) |
| `torch_thread` | torch threads (meta key; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `training_heldout` | training held-out set (key) |
| `traslazione_fit, traslazione_fit_mm, scarto_diretta_meno_k1_mm` | translation share of the fit FR^2, fit translation in mm, gap direct minus k = 1 in mm: grandezza values in shares.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `traslazione_rel_max` | maximum relative translation (experiments/guided_fit/G1bis_e5check.json) |
| `tutte` | all (row subgroup, data value) |
| `tutte / tutti` | all (values of set / subset columns) |
| `uguale` | equal (json key) |
| `uno_su_k` | one over k (experiments/runs/evidence/posthoc/composition_mech/) |
| `uno_su_k, pendenza_LS_dP_su_dPgt, rapporto_mediana` | 1/k, LS slope through the origin of d_P on GT d_P, median of the per-pair ratio: alpha.json keys, also read by decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `v_max_campione` | maximum of v on the sampled triples (csv column) |
| `v_max_violazioni` | maximum of v over the violating triples (json key) |
| `v_mediana_violazioni` | median of v over the violating triples (json key) |
| `v_p99_violazioni` | 99th percentile of v over the violating triples (json key) |
| `valore` | value (column / key) |
| `varianti` | variants |
| `varianti_different` | different variants (json key) |
| `verdict values "PASSA" / "SR SI, FR NO" / "NO" / "NON RISOLTO" (d3_stats.py)` | PASSES / SR YES, FR NO / NO / UNRESOLVED: values in readings.json, kept as data |
| `verifica finta` | "fake check": content of the fake code_snapshot.py written by the test (experiments/backbone_ablation/test_compact_launch.sh) |
| `verifica_s` | verification time in seconds (json key) |
| `verifica_vs_cost_famos_rel` | relative difference of the verification time against cost_famos (json key) |
| `vertici_template_nicp` | NICP template vertices, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `viste` | views: column of synthetic.csv naming the view subset of each row (experiments/pervertex/pv_eval.py) |
| `vs_fonti, celle, fonti` | controls.json keys: against the sources, cells, sources (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `vs_nostro` | versus ours (delta type) |

Values of `license_vocab` in `training_records/FORMA-Open/views_used.npz`, kept as recorded:

| Value | Meaning |
|---|---|
| `Apache-2.0 (google/GNM, NOTICE)` | GNM Head, Apache-2.0 with its NOTICE |
| `CC-BY-4.0 (FLAME 2023 Open, restrizioni d'uso)` | FLAME 2023 Open, CC BY 4.0 with usage restrictions |
| `MIT (ICT-FaceKit Light, commit da5f95a)` | ICT-FaceKit Light, MIT, at the recorded upstream version |

## Integrity

```bash
sha256sum -c SHA256SUMS
```

Local paths, host names, cluster partitions, job and commit identifiers and personal names are replaced with
placeholders (`<local-path>`, `<host>`, `<partition>`, `<job>`, `<commit>`, `anonymous`); the experiment folder is named
`experiments/` and the project `FORMA`.

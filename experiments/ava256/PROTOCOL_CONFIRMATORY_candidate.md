> English translation of the original protocol file experiments/ava256/PROTOCOL_CONFIRMATORY_candidate.md; original SHA-256 8690afbe6c8d7b6530cc928ca9a78a79416e82e0c133b213ce6ed64096a2c7d2. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Ava-256: protocol of the confirmatory test (v9, FROZEN on 13 October 2026; frozen code `<commit>`)

> **v9, FROZEN. Frozen code: commit `<commit>`** (`<commit>`): on Ava-256 it is
> run ONLY from a worktree at that commit, with `CONF_FROZEN_COMMIT=<commit>`
> (`experiments/ava256/conf_worktree.sh`); fingerprints and command in `experiments/ava256/FROZEN.md`, git tag `ava256-frozen`.
>
> **Changes of v9 with respect to candidate v8** (sha256 `d1364505a97e2d3127557341ecfbc173807d7d6c3ad402b4cbae13fd8564bfee`,
> commit `<commit>`): document only: frozen code fixed at `<commit>`, sha of `v3_work/mm/model.py` and
> `v3_work/stream/sources.py` in Sec. 11.1 at that commit, removed the condition on the "commit to be frozen".
>
> It is the draft of 11 October (`PROTOCOL_CONFIRMATORY_bozza.md`, sha256 `38ce3a5d...`,
> commit `<commit>`) completed with the decisions of the lead author of 12 October (Sec. 5-9, 11-13), plus the amendment on the use
> of the 56 calibration subjects (Sec. 10). The text of Sec. 1-4 is that of the draft, except for the v2 notes in Sec. 2.
>
> **Changes of v8 with respect to candidate v7** (sha256 `8156154b5bc2d1b9847cbb5b2502ee305ac727ccd44e41d925d7196d0a2f8048`,
> commit `<commit>`): objections of the targeted internal review of v7.
> 1. **diffusion-net clone** (Sec. 11.10, 11.1): `conf_common.verify` checks commit (`b1019b0`) and clean tree of the
>    clone, as for ULRSSM; `loaded_modules` records the imported files of the clone (`diffusion-net/<percorso>`, sha256
>    in Sec. 11.1) and gives an ERROR for every module under the repo or the worktree that resolves outside, except for the listed clones
>    (`conf_common.EXTERNAL_CLONES`) and the installed libraries of the venvs (`site-packages`).
> 2. **Node of fit B in the outputs**: `bp_fit.py`, `bp_fit_e1.py` and `bp_e2.py crop` write `host`; the reader of fit
>    B (`conf_desc.py`, `fit_hosts`; `conf_eval.py` does not read fit B) compares it with `nodes.bp`, as for R6.
> 3. **Resumption of `conf_head`** after an interruption between the arms (Sec. 12): arm with complete npz and recorded sha256
>    -> skipped; otherwise stop.
> Acceptance test (`guard` with the new cases, tracing redone, numerical acceptance tests redone from the worktree): Sec. 11.2.
>
> **Changes of v7 with respect to candidate v6** (sha256 `8c8e88092e32d7ddbcdb5694696fe301ee8bcc3885d418e92e88a218a032e1c0`,
> commit `<commit>`): third round authorised by the authors after the blocking objections of the final internal review of v6; ONLY
> points A-F corrected.
> - **A. Frozen code guaranteed at runtime** (Sec. 7 Execution, 11.9, 11.1). On Ava-256 everything runs from a git worktree
>   at the frozen commit (`experiments/ava256/conf_worktree.sh`); `conf_common.verify` checks HEAD = `CONF_FROZEN_COMMIT`
>   (mandatory with `freeze`) and no modified tracked file; `experiments/ava256/conf_run.py` launches every Python step and
>   records the sha256 of ALL imported repo modules (also in child processes), compares them with the commit and
>   writes them to `verify.json`, `<evidenza>/modules/`, `conf/controls.json` and `conf/modules.json` (next to `rules.csv`),
>   `embed/*.json`, `head/*.json`. Sec. 11.1 now lists the 127 modules imported by a complete acceptance test of the chain
>   (spec `hifi3d_trace.json`), obtained automatically, plus the non-module files. One correction made necessary to
>   run from a worktree: `blmm.rel` takes the resolved paths relative to the repo that contains `datasets/` (in the
>   main repo nothing changes).
> - **B. R6**: `conf_head.py fit` stops on a node other than `head.node` and, with `freeze`, does not overwrite
>   `head/<braccio>.npz`; `conf_eval.py` rejects a head computed on another node.
> - **C. Sec. 12**: clause for frozen code that crashes on Ava-256 (minimal one-line correction, with the
>   diff; if it touches the chain of R1-R7, the rule is unresolved).
> - **D. Nodes in the code** for fit B (`<host>`, `conf_common.py host --role bp`) and for ArcFace (`<host>`,
>   the node of G0 and of the v4 acceptance test, `desc.arcface.node`), like the GPU class for A100 and L40S; `--nodelist`
>   in the usage lines of `conf.sbatch`.
> - **E. Line citations** of `deltas.csv`, `results.md` and `fm_eval.py` referred to the commit (`@<commit>` for the
>   matrix, `@<commit>` and `@<commit>` for the protocols).
> - **F. ULRSSM**: readings declared on Ava-256 only `pair_fr` and `tpl_sr`; `pair_sr` and `tpl_fr` come out with
>   `prereg_declared` = False (spec `desc.ulrssm.readings_declared`, `fm_plugin.json` of Ava-256, reading of `conf_desc.py`).
> - `fm_eval.py` of the matrix is at version `<commit>` (sha256 `9101b3f9...`; functions of the chain with identical AST).
> - Acceptance test of the checks and of the tracing: Sec. 11.2.
>
> **Changes of v6 with respect to candidate v5** (sha256 `6b79aadee9e67c4c25d1a66d9f51388f06613f4e6d6b3b06e1d773b86d1cef91`,
> commit `<commit>`), with the rule of Sec. 14:
> 1. **ULRSSM enters as DESCRIPTIVE** (Sec. 9): declared variant `faces_xyz` (selection `selection.json`, fixed
>    before the evaluation views), per-pair readings with GT FR (`pair_fr`) and via template with GT SR (`tpl_sr`);
>    `pair_sr` and `tpl_fr` come out of the same computation and are reported like the other readings. Code
>    `experiments/competitors/ulrssm/` (`--spec`), called by `conf_desc.py` (steps `desc-ulr-run`, `desc-ulr-merge`); sha256 of
>    code, final checkpoint and `selection.json`, commit of the clone `~/ext/ulrssm` (`0625cbc`) in Sec. 11.1.
>    GPU constraint: L40S, the class of the development evaluation. Acceptance test on HIFI3D on a declared subsample
>    with the tolerance fixed beforehand (Sec. 11.2).
> 2. **Hybrid FM excluded for good**: not ready (no code, variant or commit), by the rule of Sec. 14.
> 3. Sec. 14: no **[pending]** field remains open.
>
> **Changes of v5 with respect to candidate v4** (sha256 `f0d60531173b3aa9a6eacf12b3357bc9b0e8421220aa7ce249c0e65a200c58d0`,
> commit `<commit>`), decisions of the lead author of 13 October:
> 1. **Embedding on A100** (Sec. 7.1, 7 Execution 4): on Ava-256 the embedding runs on the GPU class of the development
>    embeddings, the A100s of `<host>` (`-p <partition> --qos=<qos> --gres=gpu:a100:1`; short
>    evaluation job, restartable). It is a constraint like the node of fit B; `conf_embed.py` checks it (`embed.gpu` = `A100`
>    in the spec). The TF32 of the container stays active, as in development.
> 2. **Tolerance of the embedding acceptance test** (Sec. 11.2). The v4 tolerance, 1e-4 on Z and distances, **was below the
>    reproduction noise already known in development**: A100 against A100 with recomputed operators, max |dz| 2.8e-4 (pool of
>    D3 against store) and 5.2e-4 (K7 of D3). New tolerances, declared BEFORE the acceptance test on A100: Z 1e-3; d_F (cal. and
>    non-cal.) 0.1 mm; d_P 1e-3; Spearman and CI 1e-3. **The out-of-tolerance outcome of v4 on L40S stays recorded**
>    (`shakedown/embed_l40s.json`), with its tolerance of the time. Acceptance test redone on A100: Sec. 11.2.
> 3. **Compositions of the baselines with k** (Sec. 9): no longer "fixed" but **not computed on Ava-256**: no code
>    in the frozen chain. No new code.
> 4. **The crop leaves the confirmatory part** (Sec. 5, 6, 8, 13): R4 (cal. d_F against ICP + Chamfer in mm on the group
>    `crop`) leaves the Holm family, which goes from **m = 10 to m = 9** (integer thresholds recomputed, Sec. 6); the group
>    `crop` and R4 are still computed and reported in full as descriptive, and in the supplementary as a limitation.
>    **Rationale**: it is a scope choice of the paper, not an outcome. The crop is outside the main thesis by an
>    earlier decision (11 October: the border crop leaves the thesis and stays among the limitations). The choice is made BEFORE
>    any reading of Ava-256 and is declared with the development evidence already here: with the crop NoW metrical is above
>    our d_F (Sec. 9.2: HIFI3D +0.133 [+0.069, +0.203], FaceScape +0.170 [+0.083, +0.260]) and R4 has the CI above 0 in
>    both seeds only on HIFI3D (Sec. 8). Code: `conf_eval.py` (`RULES` without R4, `DESC_RULES`, m = 9), sha256
>    in Sec. 11.1; acceptance test redone (Sec. 11.2).
>
> **Changes of v4 with respect to candidate v3** (sha256 `955c13b9491af3a129e7d6a9b03e0bbf6aca06f089437eba37a7848ab7175451`,
> commit `<commit>`): closed the two **[pending]** code fields of Sec. 14 (points 3 and 4) with the standard of v3:
> code written before the freeze with a single `--spec` path, acceptance test on HIFI3D with the tolerances written before
> running (Sec. 11.2), sha256 of every file (Sec. 11.1). Nothing has been run on Ava-256.
> 1. **Embedding** (Sec. 7.1, 10, 11): `experiments/ava256/conf_embed.py` (steps `embed-stage`, `embed` of `conf.sbatch`): the two
>    seeds (and C3M e123, descriptive) on the 1,200 meshes of `eval_view`, the two seeds on the 280 without crop of `calib_view`;
>    `areanorm` operators k_eig 128, `eval_v3.py` + `zs_embed.py` with the arguments of `d3_embed.sbatch`, scale
>    tables of `datasets/AVA256/scale/`, R from `frame.json`, L40S GPU; no GT in the embedding (subject names from a
>    file of ids only). Acceptance test: the 600 meshes of `form_hifi` and the NON-evaluated pool of D3 redone: **out of tolerance**
>    (Z <= 1.2e-3, Spearman <= 4.3e-4 against 1e-4: L40S against the development A100s, TF32 active in the container; recorded,
>    tolerance not widened, Sec. 11.2).
> 2. **Descriptives outside `conf_eval.py`** (Sec. 5, 9): `experiments/ava256/conf_desc.py` (steps `desc-*`): computation of
>    spectral descriptors, varifold, same-topology ICP + Chamfer, ArcFace, GW and perceptual metrics (ONLY the declared variants) and
>    reading of all descriptives (fit B read with the composition, varifold, spectral, estimated size, C3M e123,
>    ArcFace, GW, perceptual) and of the descriptive groups (per perturbation, same topology), confirmatory reading (+inf)
>    and masked reading. Acceptance test: columns recomputed against the development ones (GW and perceptual on a
>    declared subsample), reading against `full_matrix` in all groups (Sec. 11.2).
> 3. ULRSSM and Hybrid FM: unchanged (Sec. 9, 14: they enter if ready before the freeze, otherwise excluded).
>
> **Changes of v3 with respect to candidate v2** (sha256 `99bfd256517d038f3e6cefdfcfbef518359db1ba82e48765fa185a0d75c2e0f0`,
> commit `<commit>`): corrections of the six points of the blocking objections of the internal review, decided by the lead author on 13 October.
> 1. **Ava-256 pipeline written, acceptance-tested and hashed BEFORE the freeze**: a single `--spec` path
>    (`experiments/ava256/conf_*.py`, `conf.sbatch`, `blmm_*.py` and `bp_*.py` with `--spec`) for the protocols with the detector, the
>    confirmatory evaluator, the R6 block and the baselines. Acceptance test on HIFI3D from the same path, with the tolerances
>    written before running (Sec. 11.2). Commit and sha256 of every script (Sec. 11.1). Rule on bugs discovered after the
>    freeze (Sec. 12).
> 2. **Explicit exception for the protocols**: on Ava-256 ONLY the `lmk_det` variant is computed (detector, Sec. 9.1), even
>    though its plug-in has `declared: false` (Sec. 9, 9.1).
> 3. **Holm: m = 10 fixed**. Unresolved rules and R6 with a non-converging fit stay in the family with their p
>    (Sec. 6).
> 4. **+inf**: next to every piece of development evidence the column "failed = maximum distance" (FaceScape R3b from +0.069 to
>    +0.155), declared as the statistic read on Ava-256, with the expected effect (Sec. 6, 8).
> 5. **Sec. 11**: sha256 of `datasets/AVA256/template.npz` and `corr/ava256.npz`, versions of insightface and onnxruntime
>    next to the weights.
> 6. **Detector**: the check on the 24 renders of HIFI3D has tolerance 0 and is blocking; threshold on fallbacks (2% of the
>    meshes of the group) beyond which R7 and the descriptives of the protocols are "unresolved", fixed on the development rates
>    (HIFI3D and FaceScape: 1 mesh out of 600) (Sec. 8, 9.1).
>
> **Changes of v2 with respect to candidate v1** (sha256 `7df532d7...`, commit `<commit>`), decisions of the lead author of 13
> October:
> 1. R7 confirmatory: NoW metrical - NoW original > 0, GT FR, `nocrop_cross`, once only; Holm family from
>    m = 9 to **m = 10**, thresholds recomputed (Sec. 6, 8).
> 2. Landmarks on Ava-256 for NoW, NoW metrical, REALY, Stirling: insightface detector `1k3d68` on a frontal render,
>    pipeline of `pr_noise.py` / `pr_noise_detect.py` (`<commit>`), frozen parameters (Sec. 9.1).
> 3. REALY: keypoints beyond 68 and regions from the FLAME oracle (map of `datasets/AVA256/corr/`), with the condition of
>    non-applicability (Sec. 9.1); definition of the landmarks on the originals of the 56 (Sec. 10).
> 4. NoW metrical against d_F: descriptive, delta and two-sided CI always reported; expected limitation (Sec. 9.2).
> 5. Failed rows of the per-pair methods = +inf (maximum rank) in the confirmatory reading; mask = descriptive (Sec. 6).
> 6. Note on `split.json:526` (Sec. 2); list of the descriptives with the declared variant (Sec. 9); pending fields
>    updated (Sec. 14).
>
> It becomes binding only when:
> - all **[pending]** and **[lead author, pending ...]** fields are fixed (list in Sec. 14);
> - the lead author commits its text with its sha256.
>
> Only then is an evaluation on Ava-256 launched. The tools are already extended (v3 and v4, Sec. 7, 9 and 11): the code
> of the chain, embedding and descriptives included (v4), is written, acceptance-tested on HIFI3D and hashed; it has never been
> run on Ava-256.
>
> **Status at 13 October** (as in the draft): on Ava-256 there exist only data, GT (200 evaluated, 56 calibration) and
> checks of the views. No model, embedding, baseline, detector or performance metric has been computed on
> Ava-256. To write this candidate only the following were read: the fingerprints of `freeze_manifest.json`,
> `freeze_manifest_supp.json`, `calib_manifest.json`, the rule and the counts of `split.json` and the aggregated numbers of
> `corr_summary.json` (v2: coverage of the FLAME map); no GT file. v3: in addition `frame.json` (u, R, t in the spec),
> the ids of `split.json` (in the spec), the list of keys of `template.npz` and `corr/ava256.npz` (not the values) and the
> sha256 of the bytes of these two files; no mesh, no GT. v4: no additional Ava-256 file; the spec only adds
> paths (embedding sets, scale tables, folders of the descriptives), the checkpoint of C3M e123 and the declared
> variants of the descriptives.
>
> **Review of 11 October** (from the draft). The internal review raised objections on the data; the corrections of the lead author were
> applied BEFORE any evaluation (README, section "Changes"):
> - views subdivided 1-to-4;
> - patch with 4 rings and NoW fingerprint;
> - split 56 + 200;
> - u = 1 declared;
> - stability over all frames;
> - freeze with fingerprints.

## 1. Domain

- **Ava-256** (Meta, Codec Avatar Studio, NeurIPS D&B 2024): 256 people captured in a dome with 172 cameras,
  Pittsburgh, 2021-2023; 124 men, 124 women, 6 non-binary, 2 undeclared; adults, skewed towards light skin
  and under 35 years (DATASHEET). Licence CC BY-NC 4.0 (README, section Licenza).
- **Never computed by the project** before this draft: it is the virgin test "in the strong sense" of
  `literature/UNTOUCHED_TEST_SET_2026-10-11.md` (Sec. 3).
- **Meshes:** registrations from Meta's internal kinematic tracking (not scans), topology with 7306 vertices that
  **extends that of Multiface** (same indices for the 5471 vertices of Multiface). Multiface (13 people, same
  lab) was used in development and is among the 8 domains that define the unified region. The people of Ava-256
  are new, but the acquisition domain is not independent of Multiface.
- **Visible surface:** the tracking follows beard and hair (a subject with a thick beard lies at 8.0 mm from mu against 3.9
  median). The GT measures that surface, the same one the methods receive.

## 2. Subjects and split (frozen)

- Neutral of each person: the frames of `EXP_neutral_peak` (7-54 per person, median 15), with the FaMoS rule
  (`ava_neutral.py`). A single session per person. 256 valid out of 256.
- **Fixed split** (`ava_common.split`, `split.json`): the 256 sids in order of
  sha256(`ava256-confermativo-calibrazione-2026-10-11:` + sid); the rule depends only on the ids.
  - **the first 56 are calibration subjects**: NICP template, fit B region, L_d and cs_ref (Sec. 7). They are never
    evaluated, by any method. **Use extended to the adapted head of R6 and, for the geometry of the originals only, to the
    definition of the landmarks of the protocols, by the amendment of Sec. 10;**
  - **the other 200 are the evaluated subjects**: 19,900 subject pairs.
  - **Note (v2).** The field `use` of `split.json:526` ("ONLY NICP template, fit B region, L_d and cs_ref; never
    evaluated, by any method", English translation of the original field) must be read together with the amendment of Sec. 10: adapted head of R6 and definition of the
    landmarks of the protocols. `split.json` is not modified (its fingerprints are in Sec. 11).
- The 5 subjects flagged by the quality checks (4 among the evaluated ones) stay. No exclusion after the numbers; a
  method that fails on a mesh produces missing rows, counted and reported (common mask, like `fact_paired.py`;
  v2: the failed rows of the per-pair methods are +inf in the confirmatory reading, Sec. 6).

## 3. Region and GT (frozen)

- Region: the 1478 points of the unified region, carried over to Ava-256 by `correspond.py` (coverage 1478/1478;
  landmarks: residual 0.49 mm, held out 0.65 mm; Chamfer 0.208 mm).
- **Primary GT: FR** (mm, robust per-identity rigid alignment to mu, `train_fr_sr.py`); **secondary: SR** (pre-shapes at
  centroid size 1). Unit: mm, declared (README, change 5).
- GT of the test: `datasets/AVA256/gt/ava256_eval_{fr,sr}.npz`, on the 200 evaluated subjects, rows in `ids.json`.
  Content fingerprints (sha256 of `D_orig` float32 and of the names):
  - FR: `9ccc80ba339c79a3aa6133a7f2c0d03dce4a9466dce90e8cff11f67a7954ea47`
  - SR: `33da2b51ea16af303cbd5e0f3c95c420fcc6629bc4b78049f2719380492392b8`
- **GT noise** (GT against GT only, 256 subjects; descriptive reference, not a criterion):
  - neutral against the repeated neutral of `EXP_eye_neutral`: Spearman FR 0.972, SR 0.966. It is an estimate of the noise between
    different segments of the same session, inflated by the expression present in the repeated segment;
  - **it is not a ceiling for the Spearman correlations of the methods**: views and GT come from the same neutral, so the noise between
    segments does not enter between view and GT;
  - the Multiface map in place of the new one gives Spearman FR 0.996.

## 4. Views (frozen)

- `datasets/AVA256/eval_view/npz/id<950000 + k>_GTready_<topology>.npz`: **200 evaluated x 6 = 1,200 meshes**.
  - Topologies: `original`, `remesh`, `crop`, `noisy`, `down8k`, `up60k`.
  - The `original` is the neutral in the NoW patch, with outer border, mouth and eyelid openings, subdivided 1-to-4.
  - Code: the same as HIFI3D, FaceVerse and FaceScape dev.
  - mm, native frame of the data: no rigid alignment of the GT in the inputs.
- `datasets/AVA256/calib_view/npz/`: the 56 calibration subjects x 6 = 336 meshes, without GT.
- Equivalence with the dev views (`view_qc.json`): mean edge of the original 1.86 mm, normal displacement of the remesh
  0.134 mm, edge of down8k 3.46 mm, all within the ranges of HIFI3D, FaceVerse and FaceScape dev. 4 border rings
  in every topology.
- Coverage of the GT inside the view: 1434/1478 points on triangles of the view, 1472/1478 with all three vertices. The remainder
  (0.35% of the area weight) lies on the eyelid margins and on the lip line.
- **Content fingerprints** in `experiments/ava256/freeze_manifest.json`: meshes, GT and scale table.
  - **The evaluation tool calls `experiments/ava256/ava_freeze.verify_frozen()` before reading any file of
    Ava-256**; a single mismatch blocks the evaluation (complete checks in Sec. 11).
  - `up60k` cannot be regenerated bit for bit: THESE meshes are evaluated.
- No operator and no embedding exist to date.

## 5. Groups and rows

Row = pair of different evaluated subjects (a < b) and ordered pair of DIFFERENT topologies (t_a, t_b); GT of the row = GT
of the subject pair.

| Group | Role | Topologies | Ordered pairs | Rows (200 subjects) |
|---|---|---|---|---|
| `nocrop_cross` (without crop) | **primary** | original, remesh, noisy, down8k, up60k | 20 | 19,900 x 20 = 398,000 |
| `crop` | **descriptive** (v5; was secondary) | crop against one of the other 5 | 10 | 19,900 x 10 = 199,000 |
| `all_cross` | secondary | all 6, crop included | 30 | 19,900 x 30 = 597,000 |

- **Definitions = those of the unified matrix** (`experiments/full_matrix/fm_eval.py@<commit>:473-477`, `groups_of`, commit
  `<commit>`): `cross = (t_a != t_b)`, `crop = (t_a == "crop") | (t_b == "crop")`;
  - `nocrop_cross` = `cross & ~crop` (in fm_eval the set is called `nocrop`);
  - `crop` = `cross & crop`. The rows have different topologies, so "at least one crop mesh" coincides with "exactly
    one": crop - crop lies only in the same topology, which is descriptive;
  - `all_cross` = `cross`.
- **Descriptives** (no confirmatory reading), with the definitions of fm_eval:
  - per single perturbation P (`with_perturbation`: P on one side, the other a different topology without crop; for P =
    crop it coincides with `crop`);
  - same topology (different subjects, t_a = t_b, per P and all, crop - crop included: 19,900 x 6 = 119,400 rows;
    definition of Sec. 6 of `experiments/runs/evidence/baselines_param/PROTOCOL_amendment_3.md`).

## 6. Statistics

- Per method and group: **Spearman** between the distance of the method and the GT over the rows, weighted c_a c_b like
  `fm_eval._rep` (ranks of the repeated rows, Pearson).
- **Replicates** (bootstrap over subjects, 1000 replicates): for each group a new generator
  `np.random.default_rng(20261011)`; replicate 0 = counts all 1 (the point); replicates 1-1000 =
  `np.bincount(rng.integers(0, 200, 200), minlength=200)` on the 200 evaluated subjects ordered as in fm_eval (`fm_eval.py@<commit>:763-765`,
  with this seed in place of that of T1).
  - The seed restarts in each group, so the counts are the same in all groups, for all methods, for the two
    seeds of the model and for all deltas.
- **95% CI**: percentile over replicates 1-1000, reported for every Spearman and every delta, without correction.
- **Paired deltas** a - b on the same rows and replicates. **p = P(delta <= 0)** = fraction of the 1000 replicates with
  delta <= 0 (`p_le0` of fm_eval).
  - Resolution 1/1000: the minimum p other than 0 is 0.001; p = 0 is reported as "< 0.001".
- **Multiple comparisons: Holm**, per model seed, on the family {R1, R2a, R2b, R3a, R3b, R5a, R5b, R6, R7}:
  **m = 9** hypotheses (v1: 9; v2 adds R7: 10; v5 removes R4, crop group, now descriptive), one-sided level 0.025.
  - Procedure: p sorted p(1) <= ... <= p(m); H(i) is rejected as long as p(i) <= 0.025 / (m - i + 1); the first one that
    does not pass stops the procedure. With equal p the order among the hypotheses does not change the outcome.
  - In integers, to avoid rounding: with k(i) = number of replicates out of 1000 with delta <= 0, H(i) is rejected if
    **k(i) (m - i + 1) <= 25**. Thresholds for m = 9 (v5):

    | i | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|
    | m - i + 1 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 |
    | 0.025 / (m - i + 1) | 0.0028 | 0.0031 | 0.0036 | 0.0042 | 0.0050 | 0.0063 | 0.0083 | 0.0125 | 0.025 |
    | maximum k (k (m - i + 1) <= 25) | 2 | 3 | 3 | 4 | 5 | 6 | 8 | 12 | 25 |
    | maximum p (k / 1000) | 0.002 | 0.003 | 0.003 | 0.004 | 0.005 | 0.006 | 0.008 | 0.012 | 0.025 |

  - The most severe threshold is 0.025 / 9 = 0.0028: with the resolution of 1/1000, p <= 0.002 suffices (at most 2 replicates
    out of 1000 with delta <= 0), still above 0.001.
  - **R3a, R3b and R7 do not depend on the seed** and are computed once only: the same p enters both families.
  - **Fixed m (v3; v5: m = 9).** Each family always has the 9 hypotheses. An "unresolved" rule (Sec. 8) and R6 with a
    non-converging head fit (`success` = False, Sec. 10) **stay in the family with their p** and occupy their
    place in the ordering: they are not removed, not replaced, they do not change m. Their outcome stays that of Sec. 8
    (unresolved) or of the rule below; the non-converging fit is reported alongside.
  - Code: `conf_eval.holm` (Sec. 11.1), in integers: H(i) is rejected as long as 40 k(i) (m - i + 1) <= n, n = finite
    replicates (1000: k(i) (m - i + 1) <= 25).
- **Outcome per comparison:**
  - confirmed: in **both** seeds Holm rejects and the point delta is > 0;
  - **R3a, R3b, R7**: the rule "confirmed in both seeds" **does not apply** (no model seed enters the
    comparison: a single delta, a single p). They are confirmed if Holm rejects them in **both** families (the thresholds
    can differ, because the other p values depend on the seed) and the point delta is > 0;
  - unresolved: according to the rule of Sec. 8, which prevails;
  - not confirmed: all other cases.
- GT FR for d_F and the distances in mm; GT SR for d_P and the size-normalised distances (cs). The other GT is reported without
  being read.
- **Failed rows of the per-pair methods (v2, decision of the lead author).** In the confirmatory reading a non-finite distance of
  a per-pair method of the family (ICP + Chamfer in mm and cs, per-pair NICP in mm and cs, NoW original, NoW metrical)
  is **+inf**: maximum rank, tied among the failed rows (mean ranks of `rankdata`). The row stays.
  - It is the "sensitivity failed NICP = maximum distance" of fm_eval (`fm_eval.py@<commit>:827-833`, value
    nanmax x (1 + 1e-9)), which gives the same ranks, extended to all per-pair methods of the family.
  - The failed rows count anyway for the "unresolved" rule (Sec. 8).
  - **It is the statistic read on Ava-256 (v3).** On development the corresponding column is the step "failed NICP =
    maximum distance" of `full_matrix/deltas.csv`, cited next to each piece of evidence of Sec. 8 (the mask stays
    reported, descriptive). On the development domains the per-pair methods of the family that fail are only the two per-pair
    NICPs (`full_matrix/controls.json`: `rows_dropped_by_column_cross` = only `mm_nicp_p2tri`, `cs_nicp_p2tri`), so
    the step coincides with the +inf reading (verified in the acceptance test, Sec. 11.2).
  - **Expected effect, asymmetric.** The +inf penalises only the method that fails. The per-pair NICP fails on rows
    chosen by the topology (up60k: 25.9% of rows lost on FaceScape), not by the GT: put at the end, they lower its
    Spearman. The rules with b = per-pair NICP become more favourable to a: on FaceScape R3b from +0.069 to **+0.155**,
    R2b from +0.286 / +0.295 to +0.362 / +0.370, R5b from +0.349 / +0.355 to +0.431 / +0.438; on HIFI3D (970 rows lost out of
    148,500) the shifts are 0.01 at most. The other rules change only because of the rows brought back (R1 on FaceScape
    from +0.207 to +0.192). If a per-pair method fails a lot on Ava-256, the rule is also "unresolved" (Sec. 8):
    the +inf does not decide on its own.
- **Common mask** (like fm_eval): the rules are read on the rows of the group where all **per-mesh** columns
  of the confirmatory family are finite:
  - cal. d_F, d_P and adapted head of the two seeds;
  - NICP on template in mm.

  The per-pair columns (ICP + Chamfer in mm and cs, per-pair NICP in mm and cs, NoW original and metrical) do not remove
  rows: +inf, above. The descriptives sit on this mask; if they have holes, in a separate step on their finite
  rows, with the references on the same rows (plug-in rule of fm_eval).
- **Masked version (descriptive)**: the same rules on the v1 mask, i.e. the rows where ALL the
  columns of the family (per mesh and per pair) are finite. It is reported alongside, not read.

## 7. Methods and their calibration (all fixed before the numbers; no choice on Ava-256)

1. **Model: the two factorized seeds already evaluated in the matrix; no new run.**

   | Seed | Checkpoint (under `experiments/runs/evidence/trainer_v3/ablations/c3f_runs/`) | Step | sha256 | c (`c_median`) |
   |---|---|---|---|---|
   | s1234 | `factorized/v3_mixed_xtopo_xyz_dn_rank0.50_id0.25_z256_w128_b4_bs5_poolmeanmax_noise60_sampler-balanced_pooling-area_meanmax_inputnorm-global_areaweights-smooth_emadecay-0.999_head-factorized_seed1234__1f5d4a90/checkpoints/epoch072_ema.pth` | 21,096 (epoch 72, EMA weights) | `317532da3866e3be377bc57e26155c728db5760c61d1bfc23029b80f1a8ac84c` | 0.4052667604991996 |
   | s2345 | `factorized_s2345/v3_mixed_xtopo_xyz_dn_rank0.50_id0.25_z256_w128_b4_bs5_poolmeanmax_noise60_sampler-balanced_pooling-area_meanmax_inputnorm-global_areaweights-smooth_emadecay-0.999_head-factorized_seed2345__4de9be29/checkpoints/epoch072_ema.pth` | 21,096 (epoch 72, EMA weights) | `5489a97e93c9de25b184e69a27f68980ba61429a3ae0ff66030688d6acb690b0` | 0.40544514090039896 |

   - **Provenance.** Keys `factorized_s1234` / `factorized_s2345` of `fact_calib.CKPTS`
     (`v3_work/trainer/tools/fact_calib.py:72-74`). They are the same files as:
     - the `checkpoint` field of the embeddings read by the matrix (`fact_paired.embeddings`: `form_hifi`, `form_devfs`,
       `form_fv_expr`, step 072);
     - the `checkpoint` column of `experiments/runs/evidence/trainer_v3/factorized_calibration.csv:2-3`.

     Step from `factorized_protocol_amendment_4.md:16`. sha256 computed on 12 October; the files have mtime 9 October
     19:55-19:56 UTC, before the embeddings of the matrix (10 October 04:28 UTC). The checkpoints are outside git: the tool
     verifies their sha256 before the embedding (Sec. 11).
   - Every rule involving the model is evaluated on **both** seeds and is confirmed only if it is confirmed in both
     (Sec. 6).
   - **FR distance: calibrated d_F** = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2), with the frozen c of the table.
     - c is the primary estimate of amendment 4 (`factorized_protocol_amendment_4.md:33`, median; column
       `c_median` of the csv);
     - c comes ONLY from the synthetic held-out sets bfm, ict, gnm (`factorized_protocol_amendment_4.md:23-26`;
       `tools/fact_calib.py`). No Ava-256 data enters c.
   - **SR: d_P.** **Non-calibrated d_F**: descriptive (Sec. 9).
   - Embedding with the pipeline of the dev views of the matrix: `eval_v3.py` + `zs_embed.py`,
     `FORMA_V3_FACTORIZED_OUT=full`, clean scenario, seed 1234 (`factorized_protocol_amendment_4.md:29-30`);
     `dp_per_unit` 0.24411710201003828 (`factorized_calibration.csv`).
   - **Code (v4): `experiments/ava256/conf_embed.py`**, sets `embed.sets` of the spec:
     - `eval_view`: the 200 evaluated x 6 topologies (1,200 meshes), the two seeds and C3M e123 (descriptive, Sec. 9);
     - `calib_view`: the 56 calibration subjects x the 5 labels without crop (`diag.LABELS`; 280 meshes), the two seeds (R6
       block, Sec. 10).
     - `stage`: one link per mesh (the file of the view, unchanged) and a file of names only (`names.npz`: the ids of the
       subjects and a matrix of zeros). `zs_embed.py` reads from `--dist_npz` only the names of the subjects to keep: the GT of
       Ava-256 does not enter the embedding (`d3_embed.sbatch` passed the gt_matrix of the view).
     - `areanorm` operators k_eig 128 (`v2_work/potential/areanorm_operators.py`, like `experiments/diagnostics/d3.sbatch`) in
       `datasets/V3_OPS_CACHE/conf/ava256/<insieme>/ops`, with the count check.
     - `run`: per set and arm a new process; sha256 of the checkpoint against the spec; operators = exactly the
       staged meshes; `eval_v3.py` + `zs_embed.py` with the arguments of `d3_embed.sbatch` (`--subject_split all
       --eval_fraction 0.2 --max_subjects 0 --max_meshes_per_subject_eval 10 --preload_workers 8 --pair_mode
       cross_topology --seed 1234`, `--checkpoint_selector best_by_clean`); scale table of the set
       (`datasets/AVA256/scale/eval_view.npz`, `calib_view.npz`, domain `ava256`).
     - **Rotation of the domain**: `global_v3` reads R_d from `e12/frames.json` by domain name; `ava256` is not there, so
       it enters `global_v3.EXTRA_FRAMES` with u and R of the spec (= `frame.json`, checked by Sec. 11.8). A domain
       already present (HIFI3D in the acceptance test) must have the same R as the spec.
     - GPU mandatory (`zs_embed` would silently fall back to the CPU). **v5: A100** (`-p <partition>
       --qos=<qos> --gres=gpu:a100:1`, node `<host>`), the GPU class of the development embeddings of the
       matrix; constraint checked by `conf_embed.py` (`embed.gpu` of the spec); TF32 of the container active as in
       development. v4 indicated L40S: the acceptance test on L40S came out of tolerance (Sec. 11.2).
     - Outputs: the paths read by `conf_eval.py`, `conf_head.py` and `conf_desc.py` (`columns.models`,
       `columns.desc_models`, `head.embeddings`; checked), with one json per set and arm (sha256 of checkpoint and
       table, domain, origin of R, GPU, node, job).
   - Input at global scale: table `datasets/AVA256/scale/eval_view.npz` (`ava_scale_table.py`: same definition
     as `build_scale_table.py`, area_mm2 = u^2 area; u and R from `datasets/AVA256/gt/frame.json`).
2. **ICP / NICP baselines** (`experiments/baselines_mm`, commit `<commit>`), all in the confirmatory family:
   - ICP + Chamfer in mm and cs (cs = every mesh scaled to cs_ref, `blmm.work_coords`);
   - NICP on template in mm;
   - per-pair NICP in mm and cs.

   The compositions with k from the synthetic held-out sets (`factorized_protocol_amendment_5.md`) are descriptive.
   - Working frame in mm (`blmm.to_mm`): u = 1, R and t from `frame.json`.
   - **L_d** = median of max|V_mm - vertex centre| and **cs_ref** = median of the robust centroid size
     (`blmm.mesh_scalars`, low-pass areas k = 64), on the originals of the **56 calibration subjects**. These are the definitions of
     `blmm_scalars.py`, which in the other domains used the evaluated originals.
   - **NICP template** = mean of the originals of the **56 calibration subjects, all of them**, in the normalisation of the mode
     (`blmm.build_template`, 4096 vertices with `rng(0)`), in place of the 100 non-evaluated subjects drawn with `rng(1234)`.
3. **Fit B** of the parametric models (GNM Head and FLAME 2023 Open): **descriptive** (Sec. 9). Variant B of
   `experiments/runs/evidence/baselines_param/PROTOCOL_amendment_1.md`, code `experiments/baselines_param/bp.py` (commit `<commit>`).
   Readings:
   - `<modello>_fr` with FR, `<modello>_sr` with SR;
   - the composition form B + size B (`PROTOCOL_amendment_2.md`, k from the synthetic held-out sets).

   Configuration:
   - **Region of the model** (`bp.region`): vote on the originals of the **56 calibration subjects**, with the thresholds of `bp.py`
     (`REGION_DIST_MM` 10, `REGION_VOTE` 0.5).
   - **Frozen hyperparameters of amendment 1** (`experiments/baselines_param/bp.py`):
     - loop: `LOOP` gnm {sigma 2.0, tau 10 mm, 5 iterations}, flame2023 {sigma 2.0, tau 5 mm, 5 iterations},
       `LOOP_INNER` 5, `LOOP_MIN_KEPT` 0.25;
     - regression: `SIGMA_NOISE_MM` 1.0, `FIT_ITERS` 30, `FIT_TOL_MM` 1e-4, `JAW_BOUNDS` (-0.1; 0.6) rad,
       `FAIL_RMS_MM` 5.0.
   - **sigma = 2.0 confirmed by the lead author**: no new tuning, no sensitivity to sigma 4/8 of amendment 2.
4. **Adapted head (R6)**: Sec. 10.
5. **NoW original and NoW metrical (R7, v2)**: the ports of `experiments/competitors/protocols/` (`pr_metrics.py`, `pr_run.py`,
   commit `<commit>`; ports unchanged since `<commit>`) with the landmarks of the detector (Sec. 9.1), distance = mean of the two
   directions, NoW ICP on all points of the cropped reference (`--now-opt` 0, as in the matrix). No parameter
   chosen on Ava-256.

**Execution** (after the commit of the frozen protocol). A single spec, `experiments/ava256/spec/ava256.json` (sha256 in Sec.
11.1): view `eval_view` of the 200 evaluated subjects, `calib_view` of the 56 (NICP template, fit B region, L_d and cs_ref,
anchoring of the landmarks, R6 block), frame from `frame.json`, GT, seed 20261011, sources of the columns, folders
`experiments/runs/ava256_conf` (work) and `experiments/runs/evidence/ava256_conf` (evidence). All steps with `experiments/ava256/conf.sbatch`
(`CONF_SPEC` = the spec, `CONF_STEPS` = the steps), the SAME code acceptance-tested on HIFI3D (Sec. 11.2).
**v7, frozen code at runtime**: all jobs start from a git worktree at the frozen commit
(`experiments/ava256/conf_worktree.sh <commit> <folder>`: detached checkout of the commit, data, venvs and outputs as links),
submitted with `--chdir=<worktree>` and `CONF_FROZEN_COMMIT=<commit>`; `conf_common.verify` (point 9 of Sec. 11)
stops the job if HEAD is not that commit or if a tracked file is modified; every Python step goes through
`experiments/ava256/conf_run.py`, which records the sha256 of all imported repo modules (also in child processes) in
`<evidenza>/modules/` and stops the job (exit 3) if one differs from the commit:
1. checks of Sec. 11: first step of every job (`conf_common.py verify`; a single mismatch stops the job);
2. protocols (`conf_protocols.py`, Sec. 9.1), in a job on node `<host>` (that of the development detector):
   `versions gate define prep render detect detprep`, then `run:k/n` (the 597,000 pairs, restartable; about 1,500
   core-hours, estimated from the 30.5 core-hours of the 11,880 pairs of HIFI3D) and `merge`;
3. baselines: `blmm-scalars blmm-template blmm-pairs:<mode>:<passo>` (`blmm_*.py --spec`); fit B: `bp-fit bp-fit-e1
   bp-crop` (`bp_*.py --spec`; preregistered and vA are computed only as intermediate steps of B: the region and
   the initialisation; they are not read), on an `<host>` node (`--nodelist=<host>`, where the acceptance test reproduces
   development with mismatch 0; Sec. 11.2); v7: the node is checked in the code (`conf_common.py host --role bp`, spec
   `nodes.bp` = `<host>`), another node stops the job;
4. embedding (v4, Sec. 7.1): `embed-stage` (links, names, operators; CPU), then `embed` on an A100 (v5: `-p <partition>
   --qos=<qos> --requeue --gres=gpu:a100:1`):
   the two seeds and C3M e123 on the 1,200 meshes of `eval_view`, the two seeds on the 280 without crop of `calib_view`, in the paths
   of the spec;
5. descriptives (v4, Sec. 9, `conf_desc.py`): `desc-spectral`, `desc-icp-same`, `desc-arcface` (on an `<host>` node,
   `--nodelist=<host>`, that of G0 and of the acceptance test), `desc-gw-prep`, `desc-gw-run:k/n` (the 597,000 pairs of
   all_cross x 2 modes, restartable; in the acceptance test median 0.03 s per solution), `desc-gw-merge`, `desc-perc`;
   `desc-varifold[:k/n]` on an L40S (about 720,000 inner products; estimate ~1.5 hours from the 1,367 s of the 600 x 600 of the
   acceptance test); v6: `desc-ulr-run[:k/n]` on an L40S and `desc-ulr-merge` (ULRSSM);
6. R6 head: `head-fit` on node `<host>` (`conf_head.py`: K0, then one fit per seed, Sec. 10); v7: `conf_head.py`
   stops on another node and, with `freeze`, does not overwrite a head already written; `conf_eval.py` rejects a head
   computed on another node;
7. `eval` (`conf_eval.py`): rows, replicates, +inf, deltas, Holm, unresolved, outcomes; masked version, Sec. 9.2 and
   Spearman of the protocols alongside; `desc-eval` (`conf_desc.py`, v4): descriptives and descriptive groups (Sec. 9);
8. everything is reported, including missing and failed rows.

## 8. Reading rules

Delta = a - b (positive = a ahead). Outcomes: confirmed, not confirmed, unresolved (Sec. 6). Statistic: paired Spearman
delta with 95% CI and p = P(delta <= 0), Holm on the family.

| Rule | a | b | GT | Group | Seeds |
|---|---|---|---|---|---|
| **R1** (primary) | cal. d_F | ICP + Chamfer in mm (rigid) | FR | `nocrop_cross` | s1234, s2345 |
| **R2a** | cal. d_F | NICP on template in mm | FR | `nocrop_cross` | s1234, s2345 |
| **R2b** | cal. d_F | per-pair NICP in mm | FR | `nocrop_cross` | s1234, s2345 |
| **R3a** (finding A on real data: removing size) | ICP + Chamfer in mm | ICP + Chamfer cs (every mesh at cs_ref) | FR | `nocrop_cross` | none (once) |
| **R3b** (finding A: per-pair non-rigid deformation) | ICP + Chamfer cs | per-pair NICP cs | FR | `nocrop_cross` | none (once) |
| R4 (**descriptive from v5**: outside the Holm family, no outcome) | cal. d_F | ICP + Chamfer in mm | FR | `crop` | s1234, s2345 |
| **R5a** | d_P | ICP + Chamfer cs | SR | `nocrop_cross` | s1234, s2345 |
| **R5b** | d_P | per-pair NICP cs | SR | `nocrop_cross` | s1234, s2345 |
| **R6** (few-shot adaptation, formerly H2) | head adapted on the 56 (Sec. 10) | d_P of the same seed | SR | `nocrop_cross` | s1234, s2345 |
| **R7** (per-pair scale in the protocols: NoW original - NoW metrical < 0) | NoW metrical (Procrustes without scale + rigid ICP), landmarks of the detector | NoW original (Procrustes + ICP with scale), same landmarks | FR | `nocrop_cross` | none (once) |

**Development evidence** (synthetic and dev families only; FaMoS TEST not used). For each rule the main row is
the mask (step `common`, descriptive); below, **+inf** = step "failed NICP = maximum distance" of
`full_matrix/deltas.csv` (same folder), the statistic read on Ava-256 (Sec. 6). Rows of the matrix: `nocrop` of
`experiments/runs/evidence/full_matrix/results.md` (commit `<commit>`) for s1234 and for the scale, `deltas.csv` of the same
folder for s2345. Order: HIFI3D, FaceScape, FaceVerse with expressions, FaceVerse neutral; "x / y" = s1234 / s2345.

- **R1**: +0.106 [+0.062, +0.154] / +0.088 [+0.040, +0.138]; +0.207 [+0.160, +0.257] / +0.216 [+0.166, +0.266]; -0.035 [-0.105, +0.036] / -0.019 [-0.091, +0.049]; -0.068 [-0.139, +0.011] / -0.038 [-0.105, +0.031] (results.md@<commit>:469, 678, 880, 1075; deltas.csv@<commit>:32, 17005, 32398, 40356). CI above 0 in 2 families out of 4.
  - **+inf** (read on Ava-256): HIFI3D +0.105 [+0.062, +0.154] / +0.088 [+0.039, +0.138]; FaceScape +0.192 [+0.144, +0.241] / +0.200 [+0.149, +0.252]; FaceVerse and neutral = mask (the NICP loses no rows there) (deltas.csv@<commit>:8490, 8520, 24674, 24701).
- **R2a**: +0.134 [+0.085, +0.188] / +0.117 [+0.066, +0.171]; +0.119 [+0.030, +0.210] / +0.127 [+0.039, +0.213]; +0.091 [-0.010, +0.189] / +0.106 [+0.006, +0.201]; +0.117 [+0.013, +0.219] / +0.147 [+0.050, +0.241] (results.md@<commit>:473, 682, 884, 1079; deltas.csv@<commit>:36, 17009, 32402, 40360).
  - **+inf**: HIFI3D +0.134 [+0.085, +0.188] / +0.117 [+0.066, +0.171]; FaceScape +0.116 [+0.028, +0.207] / +0.124 [+0.037, +0.212]; FaceVerse and neutral = mask (deltas.csv@<commit>:8494, 8524, 24678, 24705).
- **R2b**: +0.253 [+0.170, +0.342] / +0.235 [+0.149, +0.329]; +0.286 [+0.229, +0.345] / +0.295 [+0.227, +0.357]; +0.102 [+0.015, +0.190] / +0.117 [+0.037, +0.194]; +0.063 [-0.027, +0.152] / +0.093 [+0.003, +0.181] (results.md@<commit>:471, 680, 882, 1077; deltas.csv@<commit>:34, 17007, 32400, 40358). The per-pair NICP fails on rows that depend on the topology: nocrop rows in the mask 98224 / 99000 on HIFI3D and 88724 / 99000 on FaceScape, i.e. 10.4% lost; up60k 25.9% (results.md@<commit>:309-311, 318, 334).
  - **+inf**: HIFI3D +0.262 [+0.179, +0.350] / +0.245 [+0.160, +0.334]; FaceScape +0.362 [+0.307, +0.416] / +0.370 [+0.307, +0.427]; FaceVerse and neutral = mask (deltas.csv@<commit>:8492, 8522, 24676, 24703).
- **R3a**: +0.285 [+0.187, +0.383]; +0.038 [+0.018, +0.058]; +0.048 [-0.004, +0.102]; +0.035 [-0.018, +0.090] (results.md@<commit>:150, 157, 164, 171); count 2 / 0 / 2 out of 4 (results.md@<commit>:276).
  - **+inf**: HIFI3D +0.284 [+0.187, +0.382]; FaceScape +0.038 [+0.018, +0.058]; FaceVerse and neutral = mask (deltas.csv@<commit>:8670, 24836).
- **R3b**: -0.017 [-0.046, +0.012]; +0.069 [+0.043, +0.095]; +0.078 [+0.022, +0.129]; +0.088 [+0.022, +0.148] (results.md@<commit>:151, 158, 165, 172); count 3 / 0 / 1 out of 4 (results.md@<commit>:277).
  - **+inf**: HIFI3D -0.009 [-0.036, +0.020]; FaceScape **+0.155 [+0.127, +0.180]** (mask +0.069); FaceVerse and neutral = mask (deltas.csv@<commit>:8671, 24837).
- **R4** (crop column; v5: descriptive, evidence reported as rationale, Sec. 6): +0.245 [+0.199, +0.294] / +0.135 [+0.088, +0.184]; +0.062 [-0.002, +0.130] / -0.011 [-0.077, +0.054]; -0.019 [-0.083, +0.050] / -0.037 [-0.102, +0.028]; -0.034 [-0.098, +0.035] / -0.044 [-0.101, +0.015] (results.md@<commit>:469, 678, 880, 1075; deltas.csv@<commit>:296, 17245, 32646, 40586). CI above 0 in both seeds only on HIFI3D.
  - **+inf**: HIFI3D +0.246 [+0.200, +0.295] / +0.136 [+0.088, +0.185]; FaceScape +0.070 [+0.003, +0.138] / -0.003 [-0.069, +0.061]; FaceVerse and neutral = mask (deltas.csv@<commit>:8754, 8784, 24914, 24941).
- **R5a**: +0.041 [-0.005, +0.091] / +0.033 [-0.027, +0.088]; +0.269 [+0.217, +0.317] / +0.275 [+0.222, +0.328]; -0.020 [-0.093, +0.055] / +0.007 [-0.065, +0.078]; -0.063 [-0.140, +0.017] / -0.025 [-0.096, +0.051] (results.md@<commit>:187-188, 198-199, 209-210, 219-220); count 1 / 0 / 3 per seed (results.md@<commit>:292-293).
  - **+inf**: HIFI3D +0.041 [-0.006, +0.091] / +0.032 [-0.026, +0.087]; FaceScape +0.254 [+0.202, +0.302] / +0.261 [+0.207, +0.314]; FaceVerse and neutral = mask (deltas.csv@<commit>:8681, 8709, 24847, 24872).
- **R5b**: +0.027 [-0.029, +0.083] / +0.018 [-0.046, +0.082]; +0.349 [+0.291, +0.401] / +0.355 [+0.290, +0.412]; +0.051 [-0.027, +0.124] / +0.078 [-0.005, +0.152]; +0.010 [-0.068, +0.095] / +0.049 [-0.041, +0.133] (results.md@<commit>:191-192, 202-203, 213-214, 223-224); count 1 / 0 / 3 per seed (results.md@<commit>:296-297).
  - **+inf**: HIFI3D +0.037 [-0.019, +0.093] / +0.028 [-0.035, +0.092]; FaceScape +0.431 [+0.376, +0.481] / +0.438 [+0.379, +0.491]; FaceVerse and neutral = mask (deltas.csv@<commit>:8683, 8711, 24849, 24874).
- **R6** (D5, EQ, d_P with SR, mean of the 4 synthetic targets, k = 50): +0.090 [+0.069, +0.109] / +0.066 [+0.043, +0.091] (`experiments/runs/evidence/diagnostics/results_d5.md:26, 36`). k = 50 is the first k of the grid with F in both seeds (results_d5.md:171-174); per target not always: FaceVerse neutral s2345 +0.018 [-0.050, +0.088] (results_d5.md:34).
  - **+inf**: no per-pair method in the rule, the +inf reading coincides with the mask.
- **R7** (reported as NoW original - NoW metrical, i.e. -delta; oracle landmarks, complete matrix,
  `experiments/runs/evidence/protocols/results.md`, commit `<commit>`): -0.281 [-0.371, -0.194]; -0.053 [-0.092, -0.018];
  -0.038 [-0.078, +0.000]; -0.021 [-0.060, +0.019] (results.md@<commit>:93, 106, 119, 132). CI below 0 in 2 families out of 4, the
  neutral one unresolved. With the detector (8% subsample, `noise_landmark/results.md`, commit `<commit>`) the Spearman values
  stay almost equal: HIFI3D 0.413 against 0.685, FaceScape 0.616 against 0.678 (noise_landmark/results.md@<commit>:24-25,
  36-37; paired delta not computed). R7 does not use the model seeds: Sec. 6.
  - **+inf**: NoW original and metrical have no failed rows on development (missing directions 0 in all plug-ins,
    `competitors_new/now_*/<dominio>.json`): the +inf reading coincides with the mask.

**Unresolved** (decision of the lead author). The rules involving a method are "unresolved" in a group if, in that
group:
- the method has more than 2% failed meshes (meshes of the topologies of the group: 1,000 for `nocrop_cross`, 1,200 for `crop`
  and `all_cross`);
- or more than 5% missing rows (non-finite distance, counted before the common mask).

For the per-pair methods (ICP, per-pair NICP, NoW original and metrical) the failure is of the row, not of the mesh:
only the threshold on rows counts, counted before the +inf of Sec. 6. For the protocols a fallback of the detector (Sec.
9.1) is not a failure of the row (the distance is finite), but it has its own threshold (v3):
- **detector fallbacks** (no face found, `1k3d68` on the box of the hit pixels, Sec. 9.1): if in a group
  more than **2%** of the meshes of the topologies of the group (1,000 / 1,200, as above) had the fallback, **R7 and all
  descriptives of the protocols** (NoW original and metrical with FR and SR, REALY, Stirling, NoW metrical against d_F of Sec.
  9.2) are "unresolved" in that group;
- **development rates** (`noise_landmark/prep/<dominio>_det.json`, `det_fallback`, job 1071153): HIFI3D 1 mesh out of 600
  (0.17%; per topology: 1 out of 100 = 1% on `noisy`, 0 in the others), FaceScape 1 out of 600 (0.17%; 1 out of 100 on `noisy`). The
  2% threshold is 12 times the overall rate and twice the worst per-topology rate observed; it is the same as for the
  failed meshes of the per-mesh methods;
- code: `conf_protocols.FALLBACK_MAX` = 0.02, applied per group by `conf_eval.unresolved`; the counts per topology
  in `<evidenza>/protocols/detprep_ava256.json`.

Unresolved rules are reported anyway, with delta, CI and p, and stay in the Holm family (Sec. 6).

Next to each rule, without reading them, the same comparisons on the development domains, already known (above), are reported.

## 9. Descriptives (all reported; no confirmatory reading)

Each descriptive is computed with the code at the indicated commit. The protocol is frozen only when no
**[pending]** remains.

**Declared variant.** For the new competitors it is the one with `declared: true` in the `fm_plugin.json` of the folder
`experiments/runs/evidence/competitors_new/<metodo>/<variant>/`, chosen on the development domains (pilots on the NON-evaluated subjects) before
this candidate. **On Ava-256 ONLY the declared variant is computed**; the variants with `declared: false` are not
computed. For the methods of the matrix without `fm_plugin.json` the variant is unique ("unique" in the table).

**Exception for the protocols (v3, unambiguous).** For NoW original, NoW metrical, REALY and Stirling the rule above does NOT
apply: Sec. 9.1 holds. On Ava-256 ONLY the `lmk_det` variant (landmarks of the detector) is computed, even though its
`fm_plugin.json` has `declared: false` (on development it is a sensitivity analysis and stays so). The `declared` field is not changed;
`conf_eval.py` reads the variant by name from the spec (`columns.protocols.variant` = `lmk_det`), not from `declared`. The
other variants of the protocols (oracle landmarks, `lmk_s1`-`lmk_s5`) are not computed on Ava-256. This holds for R7 and
for all descriptives of the protocols.

| Descriptive | Declared variant (`declared`) | Readings | Code (commit) | Status |
|---|---|---|---|---|
| Fit B GNM Head and FLAME 2023 Open | variant B (`<modello>_vb_fr`, `_vb_sr`, `_vb_comp` of fm_eval); preregistered and vA are not computed | FR (FR mesh), SR (SR mesh), composition form B + size B | `experiments/baselines_param/bp.py` (`<commit>`), amendments 1-2; Sec. 7.3, sigma = 2.0 | fixed |
| Non-calibrated d_F, of the two seeds | unique | FR | that of the model (Sec. 7.1) | fixed |
| Compositions of the baselines with k | unique | FR | `experiments/baselines_mm` (`<commit>`), `factorized_protocol_amendment_5.md` | **not computed on Ava-256** (v5): no code in the frozen chain (`conf_desc.py` does not compute it) |
| NICP on template cs | unique | SR | `experiments/baselines_mm` (`<commit>`), template of the 56 (Sec. 7.2) | fixed |
| Masked version of the rules (failed rows removed) | - | like the rules | `experiments/full_matrix/fm_eval.py` (`<commit>`), common mask | fixed |
| Varifold in mm (unit mass) | unique | FR, SR | `experiments/baselines_param/bp_varifold.py` (`<commit>`), `experiments/full_matrix/fm_varifold.py` (`<commit>`) | fixed |
| ShapeDNA k = 50, global HKS and WKS | unique (parameters of `competitors_hifi3d`) | FR, SR | `experiments/full_matrix/fm_compute.py spectral` (`<commit>`), `experiments/competitors/comp_spectral.py` (`<commit>`) | fixed |
| Estimated size (`est_cs`) | unique | FR | `blmm.mesh_scalars` (`<commit>`) | fixed |
| C3M e123 (cal. d_F, non-cal. d_F, d_P) | unique | FR, SR | checkpoint `experiments/runs/evidence/trainer_v3/factorized/c3m/runs/v3_*_compactcache-true_head-factorized_seed1234__909688e6/checkpoints/epoch123_ema.pth`, sha256 `4ab9ca4531b06b0a199cb9c50f95d9756857663f4fa2078b6f97fee5412a2b77`, c 0.25732677076342675 (`factorized_calibration.csv:8`) | fixed |
| ArcFace-render, normal map 3 views (G0) | unique (G0) | FR, SR | `experiments/full_matrix/fm_arcface.py` (`<commit>`) | fixed |
| Gromov-Wasserstein (POT) | `gw/euclid_128_cgw2` (`true`); `euclid_256_cg`, `euclid_256_cgw2` (`false`) | `fr` (mm), `sr` (at cs_ref) | `experiments/competitors/gw_percettivi/` and `gw/pilot_choice.json` (`<commit>`) | fixed |
| LPIPS alex, DINOv2 ViT-S/14, CLIP ViT-B/32, DreamSim on renders | `lpips/depth`, `dinov2/depth`, `clip/smooth`, `dreamsim/smooth` (`true`); the other 8 render variants (`false`) | `fr` (mm), `sr` (at cs_ref) | `experiments/competitors/gw_percettivi/` and `percettivi/pilot_choice.json` (`<commit>`) | fixed |
| Protocols: NoW metrical (also against d_F, Sec. 9.2), REALY, Stirling; NoW original and metrical with GT SR | `lmk_det` (detector, Sec. 9.1) **by exception** (below): it has `declared: false`; oracle landmarks and synthetic noise (`lmk_s*`) are not computed | `mm` with FR and SR | `experiments/competitors/protocols/` (`<commit>`, `<commit>`), chain `experiments/ava256/conf_protocols.py` (Sec. 11.1) | fixed |
| ULRSSM (v6: enters) | `ulrssm/faces_xyz` (`true`, `selection.json` sha256 `94f6f065...`); `faces_wks`, `zeroshot_faust` (`false`: not computed) | **declared on Ava-256 (v7)**: per pair with GT FR (`pair_fr`) and via template with GT SR (`tpl_sr`); `pair_sr`, `tpl_fr` come out of the same computation with `prereg_declared` = False (spec `desc.ulrssm.readings_declared`; `fm_plugin.json` of Ava-256 with `declared` per reading, written by `conf_desc.py ulr-merge`) | `experiments/competitors/ulrssm/` (`ulr_common.py`, `ulr_eval.py`; sha256 in Sec. 11.1), external clone `~/ext/ulrssm` at commit `0625cbcb`, checkpoint `experiments/runs/competitors_ulrssm/faces_xyz/final.pth`; chain `conf_desc.py` | fixed (v6) |
| Hybrid FM | - | - | no code in the repo | **excluded** (v6): not ready at the freeze (rule of Sec. 14) |
| Descriptive groups (per perturbation, same topology) | - | like the rules | `experiments/full_matrix/fm_eval.py` (`<commit>`) | fixed |
| Adapted head of R6 with d_F (FR) | unique | FR | Sec. 10 | fixed |

Not computed on Ava-256 (as in the matrix, where they exist only on some domains): ctrlfr, C3M e205, shaded
ArcFace (E12), OpenShape, Uni3D, fit coefficients.

**Computation and reading on Ava-256 (v4): `experiments/ava256/conf_desc.py`**, same spec, steps `desc-*` of `conf.sbatch` (Sec. 7,
Execution 5 and 7). Development functions imported unchanged; meshes = the 200 evaluated x 6 topologies, crop included (in the
matrix the crop rows came from separate scripts, here a single computation with the same functions).
- **Spectral**: `comp_spectral.spectral` (via `fm_compute._spec`) on every mesh, one BLAS thread per process.
- **Varifold**: Gram between all meshes (`bp.varifold_measure`, `geometric_kernel.inner_products`, sigma 10 / 20 / 40 mm,
  block 8192) on an L40S, restartable by rows; distance `bp_paired.varifold_distances`.
- **Same-topology ICP + Chamfer** (rows of the same-topology groups): the rule of `fm_compute.icp_same`
  (`blmm_pairs.run_items`, step `fast`, mm and cs, seed = index of the pair). The per-pair NICP and the protocols on
  these rows are not computed (as in the matrix): not applicable on those groups.
- **ArcFace** (G0): `g0_teacher.frame` and `run` on an in-memory set = the 1,200 meshes, expected rotation `x180` (R from
  `frame.json` ~ identity, like HIFI3D). Rule of `fm_arcface.py`, fixed here: if the frame check (detector on the renders,
  no GT) picks another unique rotation, that one is used and declared (`frame_note.json`); without a unique choice
  ArcFace is not computed and is reported as not applicable (`na.json`). Node `<host>` (that of G0 and of the acceptance test;
  v7: checked in the code, `desc.arcface.node`).
- **GW and perceptual metrics**: `gp_gw` (`run_prep`, `run_view`, `run_merge`) in the declared configuration `euclid|128|cgw2`
  on the 597,000 pairs of all_cross; for the perceptual metrics ONLY the four declared variants (`lpips/depth`, `dinov2/depth`,
  `clip/smooth`, `dreamsim/smooth`): only the `depth` and `smooth` colourings are rendered, the other variants are not
  computed (rule of the declared variant, above). View of `gp_common` from a generated spec (L_d and cs_ref of
  `blmm_scalars.py` on the 56); the choices of the pilot (`competitors_new/{gw,percettivi}/pilot_choice.json`) are checked
  by sha256 against the spec and against the declared variants.
- **ULRSSM** (v6): `conf_desc.py ulr-run[:k/n]` on an L40S (`--gres=gpu:l40s:1`, the class of the development
  evaluation; checked) and `ulr-merge`, with the functions of `ulr_eval.py` unchanged (`run`: meshes prepared as in
  training, features of the checkpoint, per-pair map on the pairs of different subjects, same topology included, and
  GNM template -> mesh; `merge`: via-template variant with `train_fr_sr.factor`). Before the computation: sha256 of
  checkpoint and `selection.json` against the spec, variant = that of the selection, clone `~/ext/ulrssm` at commit
  `0625cbcbb7cd007893dd665b21ef55b275563472` and without modifications (`git status`). Pairs on Ava-256: 716,400 (1,200 meshes,
  different subjects), restartable; in the development acceptance test (HIFI3D, 178,200 pairs) 36 minutes on an L40S.
- **Reading** (`desc-eval`, reads the GT; `conf_common.verify` first): rows of `conf_eval` (different topologies) + same
  topology (19,900 x 6 = 119,400, Sec. 5); groups `nocrop`, `crop`, `all_cross`, per perturbation P without crop
  (`with_perturbation`) and same-topology (all and per topology), with the definitions of `fm_eval.groups_of`;
  columns: all those of `conf_eval` + C3M e123 (cal. d_F, non-cal. d_F, d_P; c of the table), fit B (`_vb_fr`,
  `_vb_sr`, `_vb_comp`: `vb_beta` of `fit_e1.npz` and `fit_e2_crop.npz`, `bp.mesh_distances`, composition with the k of
  `calib_e2/k.json`), varifold, ShapeDNA / HKS / WKS, estimated size (`est_cs`), ArcFace, GW (`fr`, `sr`), the four
  perceptual metrics (`fr`, `sr`). Two readings, with the replicates of Sec. 6: **confirmatory (+inf)** (mask of Sec. 6,
  failed rows of the per-pair methods of the family = +inf) and **masked** (in addition, all per-pair columns of the
  family finite). A descriptive with holes on those rows goes into the step `own rows di <colonna>` with the
  references on the same rows. Records of `fm_eval.records`: Spearman with CI, deltas `vs_nostro` and
  `scala_allineamento`; `non_risolto` per group with the rule of Sec. 8 and 9.1 on the topologies of the group. Outputs:
  `<evidenza>/desc/{spearman,deltas}.csv`, `controls.json`, `results.md`. All descriptive (Sec. 13).

### 9.1 Landmarks of the protocols on Ava-256 (v2, decision of the lead author; v3: exception, blocking check, fallbacks)

On real data exact landmarks do not exist. NoW original, NoW metrical, REALY and Stirling use the landmarks of the
**detector**: the `det` condition of `experiments/competitors/protocols/pr_noise.py` and `pr_noise_detect.py` (commit
`<commit>`), the same pipeline and the same parameters, with no choice on Ava-256. It is the `lmk_det` variant, the only one
computed on Ava-256 by the exception of Sec. 9 (the plug-in stays `declared: false`). Code of the chain (v3):
`experiments/ava256/conf_protocols.py` (steps `define`, `prep`, `gate-render` / `gate-compare`, `render`, `detprep`, `run`,
`merge`), which imports UNCHANGED the per-mesh functions of `pr_noise.py` (`_render_task`, `_prep_task`, `_task`,
`subsample`), `pr_landmarks.py` (`define`, `prep`) and `pr_run.py` (`load`, `one_pair`); `pr_noise_detect.py --dir` (v3:
only the folder of the renders as argument, the computation does not change).
- **Render** (`pr_noise.render_mesh`): one image per mesh, for all 1,200 meshes of `eval_view` (6 topologies,
  crop included), meshes in mm in the working frame (`blmm.to_mm`: u = 1, R and t from `frame.json`, Sec. 7.2).
  - Perspective camera on the +z axis, centred on the xy box of the mesh, at `CAM_DIST` = 4.0 times the extent.
  - **Fraction of the face in the render `FILL` = 0.45** (xy extent / side of the image), image `IMG` = 640 x 640.
    Chosen on 8 development renders **on the detector score alone**, without landmarks or GT: at 0.75 the detector found
    no faces (score 0.07-0.31), at 0.45 about 0.88 (`pr_noise.py:80-81`). It is not retuned on Ava-256.
  - open3d raycasting, interpolated per-vertex normals, Lambert with light `LIGHT` (0; 0.4; 1) + ambient `AMB` 0.25,
    uniform colour `ALBEDO` (0.88; 0.71; 0.61), black background.
- **Detector** (`pr_noise_detect.py`): insightface **0.7.3**, onnxruntime **1.23.2** on CPU (MICA venv,
  `external/venvs/mica`, Python 3.10.12; versions checked by `conf_common.py versions`, Sec. 11), package `buffalo_l`.
  - Detector `det_10g` (SCRFD) at 640 x 640; among the faces found **the box of maximum area** (its score
    `det_score` is recorded); `1k3d68` on its box, like `FaceAnalysis.get`.
  - No face: `1k3d68` on the box of the pixels hit by the render (fallback, counted and reported per topology).
    Threshold (v3): beyond 2% of the meshes of a group with the fallback, R7 and the descriptives of the protocols are "unresolved"
    in that group (Sec. 8; development: 1 mesh out of 600 on HIFI3D and on FaceScape).
  - Weights (sha256): `det_10g.onnx` `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91`,
    `1k3d68.onnx` `df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc`
    (`~/.insightface/models/buffalo_l/`; Sec. 11).
- **Back-projection** (`pr_noise._prep_task`, `det` branch): each 2D point along the camera ray onto the first hit point
  of the mesh; a ray that misses: the nearest hit pixel (counted and reported).
- **Use**: the 7 landmarks of NoW and Stirling = iBUG 36, 39, 42, 45, 33, 48, 54 of the detector; from these the crops of NoW
  (circle 1.4) and Stirling (1.2) and the reference of REALY (`pr_run.load` with `prep`, `pr_landmarks.realy_reference`).
- **REALY**: of its 85 keypoints, the first 68 (same iBUG indices) come from the detector. The 17 beyond 68 (REALY
  uses 4 of them: 70, 71, 76, 77) and the per-vertex region labels stay from the **FLAME oracle**, as in the development
  `det` condition (noise_landmark/results.md, "Limiti dichiarati": REALY stays optimistic), and only where the
  correspondence exists:
  - the map FLAME region -> Ava-256 template exists (`datasets/AVA256/corr/ava256.npz`, `ava_corr.py` with
    `correspond.py`): coverage of the FLAME region 1671/1671, residual on the held-out landmarks 0.65 mm
    (`corr_summary.json`);
  - the 17 keypoints beyond 68 fall on FLAME triangles inside the region (barycentric transfer; the condition
    depends only on the FLAME region: true in HIFI3D, FaceScape, FaceVerse, `landmarks/<dominio>.json`,
    `transfer_realy85_nonbary` only below 68);
  - region label only within `COVER_MM` = 3 mm from the deformed FLAME region; beyond, no region;
  - definition for Ava-256 with `pr_landmarks.define` on the spec (`conf_protocols.py define`; code `<commit>`, v3: outputs
    in the folders of the spec, `pr_common.use_roots`): template `datasets/AVA256/template.npz` (sha256 in Sec. 11),
    map `datasets/AVA256/corr/ava256.npz` (sha256 in Sec. 11), anchoring on the mean of the originals of the **56
    calibration subjects** (geometry
    only, Sec. 10). Frame of the spec = u, R, t from `frame.json` (Sec. 7.2), not the identity.
  - **Non-applicability**: if the map is missing or if `define` fails the frame check (median mean -> template
    > `FRAME_MAX_MM` = 2 mm), the correspondence on Ava-256 does not exist and **REALY is not applicable**: it is reported as
    such, with the reason, without fallbacks. An empty region in a single reference stays as on development (NaN error
    of the region, `pr_metrics.realy_pair`). NoW and Stirling do not depend on the oracle: they use only the 7 landmarks of the
    detector.
- **Pairs**: all 597,000 unordered pairs of `all_cross` (no subsample: `FRAC` of `pr_noise.py` is not
  used), both directions, distance = mean.
- **Check of the detector before Ava-256 (v3, BLOCKING)**: in the same job and on the same node as the render of
  Ava-256 (`<host>`, that of the development job 1071153), step `gate` of `conf.sbatch`: 24 meshes of HIFI3D (development
  view, `rng(1234)`, `conf_protocols.GATE_N`), render redone and detector redone, against the png files and the 2D points of
  `experiments/runs/protocols/noise/det/hifi3d` (job 1071153). **Tolerance 0**: images equal pixel by pixel, cameras
  equal, 2D points with maximum mismatch 0 px, same fallbacks. A mismatch -> `SystemExit`, the job stops before any
  render of Ava-256 and does not proceed without a decision of the lead author. Outcome in `<evidenza>/protocols/gate_detector.json`.
  In the acceptance test (Sec. 11.2) the check passed at tolerance 0, and the same holds for all 600 meshes of HIFI3D.
- **Declared limitation**: the landmarks of the detector have on development a mean error of 2.90 mm (FaceScape) and 3.54 mm
  (HIFI3D) on the 7 of NoW, 5.7-6.5 mm on `noisy` (noise_landmark/results.md@<commit>:13, 18, 203-204). NoW original and metrical
  depend on them little (<= 0.031 of Spearman even at sigma 5), REALY and Stirling a lot (with the detector REALY -0.06 / -0.20,
  Stirling -0.05 / -0.12; noise_landmark/results.md@<commit>:214-216).

### 9.2 NoW metrical against our d_F (v2, decision of the lead author): descriptive only

- Delta = NoW metrical - d_F (positive = NoW metrical ahead), GT FR, for cal. d_F and non-cal. d_F, per seed, in the
  groups `nocrop_cross`, `crop` and `all_cross`, on the rows and replicates of Sec. 6.
- The point delta and the **two-sided 95% CI** (percentile, 2.5-97.5) are **always** reported, **whatever the sign**.
  No test, no family, no confirmatory reading.
- **Expected limitation** (development, landmarks of the detector, non-cal. d_F s1234, 8% subsample,
  noise_landmark/results.md@<commit>:120, 124, 132):
  - without crop **on par**: HIFI3D +0.041 [-0.011, +0.094] (with exact landmarks on the complete matrix +0.055 [+0.009,
    +0.105], protocols/results.md@<commit>:100);
  - with the crop **NoW metrical above**: HIFI3D +0.133 [+0.069, +0.203], FaceScape +0.170 [+0.083, +0.260].

  On Ava-256 NoW metrical is therefore expected to be on par with or above our d_F with GT FR, especially with the crop.
  This is written here, before the numbers, so that the result is neither read as a surprise nor omitted.

## 10. Amendment on the use of the 56 calibration subjects (12 October 2026, BEFORE any evaluation)

**What limited the use.** The draft limited the 56 to NICP template, fit B region, L_d and cs_ref
(`PROTOCOL_CONFIRMATORY_bozza.md:42-43, 124-128, 132-133`; constraints 167-169). The same limit is in `split.json:526`
(field `use`: "ONLY NICP template, fit B region, L_d and cs_ref; never evaluated, by any method", i.e. "ONLY NICP template, fit B region, L_d and cs_ref; never evaluated, by any method").

**What changes.** The use is extended to **R6 only**: the metric head (i-e2) is adapted with **k = 56** labelled
subjects of Ava-256, i.e. all 56 calibration subjects.
- Unchanged: template, region, L_d and cs_ref (Sec. 7).
- No other method uses the GT of the 56.
- The 56 do not enter any evaluation row.
- `split.json` is not modified: its field `use` (`split.json:526`) must be read with this amendment.

**Addition of v2: landmarks of the protocols.** The originals of the 56 (`calib_view`, **geometry only, no GT**)
also serve as anchoring surface of `pr_landmarks.py define --spec` (Sec. 9.1): indices of the 68 iBUG landmarks and of the 85
REALY keypoints and region labels on the common original topology of Ava-256. It is the analogue of the "100 NON-evaluated
subjects" of the development domains (`blmm.template_subjects`) and of the same type of use as the NICP template. On the
evaluated subjects only the 17 REALY keypoints beyond 68 and the region labels are used (Sec. 9.1); the 7 landmarks of NoW and
Stirling come from the detector.

**Rationale.** D5 (development, synthetic targets) gives the first k with the criterion in both seeds at k = 50
(results_d5.md:171-174, Sec. 8, R6).

**c stays calibrated on synthetic data only** (Sec. 7.1). The GT of the 56 does not enter c.

**GT of the 56.** Frozen in `datasets/AVA256/calib_gt/` (commit `<commit>`; byte fingerprints of the files in `<commit>`).
Content fingerprints in `calib_manifest.json`:
- FR `70faa95e243b0941fd7f8664a66713d2c8f7000790df298e8dbd4f543feb6372`;
- SR `af7ed8769090cf08edfaa9bfa4681e155e0c6b3be43579972e587daab6c82d4e`;
- centroid size `76ac2f567d66fffeeec5f1ac1a724741bc4bc0fd7be037ebdefc95af60a3cfbe`.

Computed in the same run on the 256. Recomputed from the 56 alone it differs by 3.2e-8 relative (README, "GT di
calibration", independence from the batch): the dependence on the 200 evaluated subjects is only the number of common iterations
of the IRLS.

**R6 procedure: that of D5, frozen**. Sources:
- `experiments/runs/evidence/diagnostics/PROTOCOL_D5.md`, sha256 `3c2f7e7f...`, commit `<commit>`;
- code `experiments/diagnostics/d5_fewshot.py` (code `<commit>`, last change `<commit>`), `d3_e2.fit_e2`, `d3_head.fit`.

The fixed points:
- **Sources**: in D5 "all except T" (PROTOCOL_D5.md:34-36). Ava-256 is not among the sources, so they are all 8
  (`d3_stats.SOURCES`: bfm, ict, gnm, flame2023_s1, facescape, hifi3d, faceverse, famos). It is the `joint` setting of
  D3 e2 (`d3_e2.py:52-54`, FLAME 0-99), with the same blocks and the same embeddings.
- **Ava-256 block**, appended at the end of the order of `d3_stats.SOURCES`:
  - the 56 calibration subjects x 5 labels without crop (`calib_view`), embedding of the seed with x = u x dp_per_unit;
  - GT SR from `calib_gt/ava256_calib_sr.npz`;
  - pairs of different subjects and different labels: 1,540 x 20 = 30,800.
- **Configuration**: for both seeds the one chosen by the CV of D3 e2 for `joint`, r = 64, lambda = 1e-6
  (`experiments/runs/evidence/diagnostics/d3_e2_heads.csv:21, 31`). It is the D5 rule: r and lambda from the CV of D3 e2 for the
  set of sources of the head (PROTOCOL_D5.md:45-51).
  - **Source and reason for lambda**: 1e-6 is the preregistered value of D5. lambda = 1e-5 is excluded because it was chosen
    by looking at the targets (results_d5.md:208-210).
  - Declared limitation: 1e-6 lies on the edge of the grid (`edge` = True; results_d5.md:193-196).
- **Loss and fit**:
  - loss rescaled per block (`d3_e2.rescale`: GT of the block divided by its alpha0, also for the Ava block);
  - `d3_head.fit` (L-BFGS-B, maxiter 2000, initial W from the principal basis);
  - **EQ weights** (the primary of D5): every block weighs the same, 1/9 with the Ava block. The W variant of D5 is not
    computed;
  - no new CV.
- **A single head per seed**: k = 56 is the whole pool, hence there are no draws (like the whole pool in D5,
  PROTOCOL_D5.md:59-61).
- **Node**: the fit runs on <host>, the node of D3 e2 and D5 (v7: `conf_head.py fit` stops on another node,
  `conf_eval.py` rejects a head with another `host`; with `freeze` a head already written is not overwritten). With lambda = 1e-6 different BLAS libraries change the fits
  (PROTOCOL_D5.md:126-128). Node, job, outcome (`success`) and iterations are recorded; no refit. A non-converging
  fit (`success` = False) is used as is and R6 stays in the Holm family with its p (Sec. 6, v3).
- **Code (v3)**: `experiments/ava256/conf_head.py` (`fit`, Sec. 11.1): block of the domain = `head` of the spec (the 56 x 5
  labels, embeddings of `calib_view`, `calib_gt/ava256_calib_sr.npz`), `d3_e2.blocks_for(braccio, "joint")` + the
  block at the end, `d3_e2.fit_e2`, c with `d3_head.calib_c` on the 8 sources only; output read by `conf_eval.py`.
- **Reading**: delta = rho(d_h, SR) - rho(d_P, SR), same seed, `nocrop_cross` of the 200 evaluated subjects, same replicates
  (Sec. 6).
- **d_F of the head** (FR): descriptive only. **Declared deviation from D5**: D5 computes the c of the head also on the
  block of the target (PROTOCOL_D5.md:52-53, `d3_e2._refit`). Here `d3_head.calib_c` uses the 8 sources only, without the
  Ava block, because the GT of the 56 must not enter any c.
- **K0-Ava check** (before the Ava block, no Ava data):
  - the head with the 8 sources only, same configuration and same node, must reproduce c and alpha/alpha0 of
    `d3_e2_heads.csv:21, 31` within 1e-6 relative;
  - if it does not reproduce them, the mismatch is reported and the procedure continues (like K0 of D5);
  - acceptance test (v3, Sec. 11.2): on the same node, relative mismatch 0 on c and alpha / alpha0 for both seeds.

## 11. Mandatory checks in the evaluation tool

They are made before reading any file of Ava-256, in the order below. A single mismatch raises RuntimeError and blocks the
evaluation. Code: `experiments/ava256/ava_freeze.py`, `experiments/ava256/ava_calib.py` (commit `<commit>`).

1. **Manifests in git**: sha256 of the bytes of the files.

   | File | sha256 | Commit |
   |---|---|---|
   | `experiments/ava256/freeze_manifest.json` | `e485fb7c44f0638ef3111343ba8741a3febae80be35f8fcdae14ae0839d5f365` | `<commit>` |
   | `experiments/ava256/freeze_manifest_supp.json` | `c6d2157a145fa29e7a8415dc60aa1bd98e9edfdf2bc38563356cc15f16f3b02e` | `<commit>` |
   | `experiments/ava256/calib_manifest.json` | `d3657a186525dd32c7e152356047204a2bbfad86fd65a098d9895db91b1a3af7` | `<commit>` (first version `<commit>`) |
   | `experiments/ava256/split.json` | `08234346a85c84188bcba3ed54debd38b79836e77fd968e591175e5b5457b7ec` | `<commit>` |

2. **`ava_freeze.verify_frozen()`**: content of views, GT and scale against `freeze_manifest.json`. Expected fingerprints:
   - views: `eval_view` (1,200 meshes) and `calib_view` (336), one per mesh;
   - GT: `ava256_eval_fr` `9ccc80ba339c79a3aa6133a7f2c0d03dce4a9466dce90e8cff11f67a7954ea47`,
     `ava256_eval_sr` `33da2b51ea16af303cbd5e0f3c95c420fcc6629bc4b78049f2719380492392b8`,
     `ava256_all_fr` `58a3ba2c6a4217906a852bf3cf10450aa854f3557d59558f7d24ff2d013bba6e`,
     `ava256_all_sr` `5f5cb152fda3f13c9c00be3b6bf8dc3646a3cae488fd7498e4347b6a699c85cd`;
   - scale: `eval_view` `4cf3b9d30746ec2d849c67b5ff8e3c6466fec07316a5d7fb2460aad18873ee5b`,
     `calib_view` `efa76bc2068dc38adbd8d9eb0db456c254176e5dff3cd7a355fc91c3bd16338e`.
3. **`ava_freeze.verify_frozen_supp()`**: bytes of the 41 files of `freeze_manifest_supp.json`:
   - all of `gt/` (json with the unit, `ids.json`, `split.json`, `frame.json`);
   - the top-level files of `eval_view/` and `calib_view/`;
   - `scale/`.
4. **`ava_calib.verify_calib()`**: content and bytes of `calib_gt/` against `calib_manifest.json` (7 files). Expected
   fingerprints:
   - FR `70faa95e243b0941fd7f8664a66713d2c8f7000790df298e8dbd4f543feb6372`;
   - SR `af7ed8769090cf08edfaa9bfa4681e155e0c6b3be43579972e587daab6c82d4e`;
   - centroid size `76ac2f567d66fffeeec5f1ac1a724741bc4bc0fd7be037ebdefc95af60a3cfbe`.
5. **Checkpoints**: sha256 of the two `epoch072_ema.pth` (Sec. 7.1) and of C3M e123 (Sec. 9; v4: `columns.desc_models` of the
   spec, checked by `conf_common.verify` and again by `conf_embed.py` before the embedding).
6. **Detector** (v2; v3: versions): sha256 of the weights of `buffalo_l` before the first render, and versions of the packages
   in the MICA venv (`conf_common.py versions`, first step of the detector job):

   | Item | Expected value |
   |---|---|
   | `~/.insightface/models/buffalo_l/det_10g.onnx` (sha256) | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
   | `~/.insightface/models/buffalo_l/1k3d68.onnx` (sha256) | `df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc` |
   | `insightface` (version) | `0.7.3` |
   | `onnxruntime` (version) | `1.23.2` |

7. **Data of the landmark map (v3)**: sha256 of the bytes, before `define` (Sec. 9.1):

   | File | sha256 |
   |---|---|
   | `datasets/AVA256/template.npz` | `19a532492a6fcd86981ca8e91e96a273f5b697b6f36f251f322e44eff4363c68` |
   | `datasets/AVA256/corr/ava256.npz` | `475be926a1577190d8a8787feaa2827687fcf0894e694410f3d90bd01f6ea9e2` |

8. **Spec (v3)**: frame of the spec equal to `frame.json`; subjects of the spec = `evaluation_view_ids`, template and block
   of R6 = `calibration_view_ids` of `split.json`.

9. **Frozen code (v7)**: `CONF_FROZEN_COMMIT` mandatory with `freeze` (checked BEFORE every other check and
   any read); HEAD of the repo it runs from = that commit; `git status --porcelain --untracked-files=no`
   empty. In addition, for every step, `conf_run.py`: every imported repo module (log of a finder in `sys.meta_path`,
   inherited by the children) tracked and equal to its blob in the commit; the sha256 of the modules in `verify.json`,
   `<evidenza>/modules/*.json`, `conf/controls.json` and `conf/modules.json` (next to `rules.csv`), `desc/controls.json`,
   `embed/*/*.json`, `head/*.json`.

10. **External clones (v8)**: `diffusion-net` (link in the worktree, imported from `PYTHONPATH`, `experiments/env.sh:25`) at commit
    `b1019b049597711d10259ce28250f7dfc4335a2b` with a clean tree (`conf_common.external_clones`, in every `verify`);
    ULRSSM (`~/ext/ulrssm`, `0625cbcb`) is checked by `conf_desc.py` before the computation (Sec. 9). Every module that
    lies under the repo or the worktree but resolves outside and is not in a listed clone stops the step (`conf_run.py`).

Checks 1-10 are `conf_common.verify` (with `freeze` in the spec), first step of every job of `conf.sbatch` and first
line of `conf_eval.py` and `conf_head.py`; the versions of point 6 are `conf_common.versions` (MICA venv).

### 11.1 Code of the chain (v3)

Commits of the code and of the outcomes of the acceptance test (Sec. 11.2): **`<commit>`** (v3), **`<commit>`** (v4: embedding and
descriptives), **`<commit>`** (v5: embedding on A100 with the v5 tolerances; R4 outside the family in `conf_eval.py`) and
**`<commit>`** (v6: ULRSSM; acceptance tests redone with `fm_eval.py` of the regenerated matrix, `<commit>`) and **`<commit>`** (v7:
frozen code at runtime, nodes, ULRSSM; acceptance tests of Sec. 11.2 redone from a worktree at that commit) and
**`<commit>`** (v8: diffusion-net clone, node of fit B in the outputs, resumption of the head; tracing and acceptance tests redone
from a worktree at that commit).

**v8.** The tracing redone at commit `<commit>` (jobs 1074574, 1074990, 1074991, 1074992) records 131 modules: the
127 of v7 plus 4 files of the diffusion-net clone (`diffusion-net/src/diffusion_net/{__init__,geometry,layers,utils}.py`,
commit `b1019b0`), all equal to the commit or to the clone, no mismatch. v9: all the sha values of the table are those of the
frozen commit `<commit>` (the later commits of other work, e.g. `<commit>` on `v3_work/mm/model.py` and
`v3_work/stream/sources.py`, do not enter: on Ava-256 everything runs from the worktree at `<commit>` and `conf_run.py` compares every
imported module with that commit).

**v7: list obtained from the actual imports.** The modules are those recorded by `conf_run.py` in a complete
acceptance test of the chain (spec `experiments/ava256/spec/hifi3d_trace.json`: all steps of Ava-256 from the same code on 3
subjects of HIFI3D, from the worktree at commit `<commit>`, jobs 1073353-1073355; union in
`shakedown/hifi3d_trace/modules/*.json`): 127 repo modules, all equal to the commit (no mismatch). Added are the
files that are not imported modules or that the tracing does not traverse: `conf.sbatch`, the specs, `conf_worktree.sh`,
`conf_shakedown.py`, `ava_freeze.py` and `ava_calib.py` (only with `freeze`, i.e. on Ava-256) and `zs_embed.py` (run with
`runpy` by `eval_v3.py`). `pr_eval.py` is not imported by the chain (tracing) and is not in the table. On Ava-256
`conf_run.py` compares again every imported module with the frozen commit, so a module outside this table
but tracked at the commit would not go unnoticed: it would end up in `<evidenza>/modules/`. sha256 of the bytes of every script and of the specs (`conf_common.py sha`, `conf_common.SCRIPTS`, v4: two acceptance-test
specs included); the tool is not run on Ava-256 with files different from these (bug rule, Sec. 12). In
v4 the following changed: `conf_common.py` (sha256 of C3M in `verify`, list of the scripts), `conf_shakedown.py` (steps `embed`,
`desc`, `desc-eval`), `conf.sbatch` (steps `embed-stage`, `embed`, `desc-*`) and the two specs `ava256.json` and
`hifi3d_full.json` (keys `embed`, `desc`, `columns.desc_models`, `columns.desc_plugins`). In v5 the following changed:
`conf_eval.py` (R4 in `DESC_RULES`, m = 9), `conf_embed.py` (check `embed.gpu`), `conf_shakedown.py` (v5 tolerances),
`conf.sbatch` and the two specs (`embed.gpu` = `A100`). In v6: `conf_desc.py` (ULRSSM steps), `conf_common.py` (ULRSSM
scripts in the list), `conf_shakedown.py` (step `ulr`, tolerance `ulr_rel`), `conf.sbatch`, the two specs (`desc.ulrssm`);
`experiments/full_matrix/fm_eval.py` was updated by another piece of work (matrix regenerated with all plug-ins, `<commit>`):
the functions imported by the chain (`groups_of`, `records`, `plugin_columns`, `replicas`, `spectral_columns`,
`geo_columns` and the minor ones) have AST identical to `<commit>`; module constants change (e.g. `LADDER`, step 1b on the
plug-ins of the protocols with the exact landmarks, which the chain does not have), and all acceptance tests were redone with this
version (Sec. 11.2):

| File | sha256 | Origin; status |
|---|---|---|
| `experiments/ava256/conf_common.py` | `c2b5c2e4f58470543708f2b14fc34a65303df9b9a4ae739f77ee46a67d97e13d` | imported (tracing); modified (v8) |
| `experiments/ava256/conf_desc.py` | `5e310928d277cdeff484a7f7a8b704b538adb660711c89295b2bf05efc2a51ef` | imported (tracing); modified (v8) |
| `experiments/ava256/conf_embed.py` | `3173402793193dd244ddca0771b5baeae8788e64a15ab1095d50807898f922e2` | imported (tracing); unchanged |
| `experiments/ava256/conf_eval.py` | `fd5be2e4d6d943b51b64188391ffdb821e9571c8313b22dfcb8aee26aba4e3f1` | imported (tracing); unchanged |
| `experiments/ava256/conf_head.py` | `4937a7e3ae44d5eabf7e438d7558c22d3218f05467a0e11a4277509e667facfb` | imported (tracing); modified (v8) |
| `experiments/ava256/conf_protocols.py` | `7f4db409cdf1f8f7486f1ac7de12908fa24c54ab25529b93839ca91e8c257e79` | imported (tracing); unchanged |
| `experiments/ava256/conf_run.py` | `53d416b7c9a328a71a6efa25748f233f6a46fbbc8a1db4181f8176f7d707184c` | imported (tracing); modified (v8) |
| `experiments/baselines/arcface_fixed.py` | `834e8e21ac8e213eff70695875e7f7e12bfdb08d013a3b592a935670f23d21a3` | imported (tracing); unchanged |
| `experiments/baselines/common.py` | `725ebe31c86746ade6921547cd4536f823c3f9ecea54828f9cba94c9d4dc8c78` | imported (tracing); unchanged |
| `experiments/baselines/geometric_kernel.py` | `8b1c81fe831d1a9fca8af5f96adf5f0f2ebebca629e7c3bedc511a95104550bd` | imported (tracing); unchanged |
| `experiments/baselines/geometric_matrix.py` | `6fffb91758430e518246562ff7016746eb5a09168e43749d1047d704e1ea4955` | imported (tracing); unchanged |
| `experiments/baselines_mm/blmm.py` | `9c893b2cb3ca150d92cd21844dfeafae105c204ec559e635fb5c8e2800949446` | imported (tracing); unchanged |
| `experiments/baselines_mm/blmm_eval.py` | `7d439122deadd5c1502492c15ca463681984a2ca24fb8e2863d372c7fd12cda8` | imported (tracing); unchanged |
| `experiments/baselines_mm/blmm_pairs.py` | `34bde06d2b454090891700591d0b78a0ea1960bdff67a14c423d06db90c26788` | imported (tracing); unchanged |
| `experiments/baselines_mm/blmm_scalars.py` | `b34b8cfbf3bdf562bf698f274d5a8ebd2ffcb786d7bc7e088fb59536f41ae37d` | imported (tracing); unchanged |
| `experiments/baselines_mm/blmm_template.py` | `870a422674597ddb2a9adebceed13dd0fb791728ef94a806ba3a385aaed19496` | imported (tracing); unchanged |
| `experiments/baselines_param/bp.py` | `0f8dd0571593c512a002463736a1e6cca244395cc78d7f6694793f13d572177c` | imported (tracing); modified (v8) |
| `experiments/baselines_param/bp_e2.py` | `3d4ce9d209e95637e9d4c8368bc76da551fb64f81fc1a7715a7070c80a2c67e8` | imported (tracing); modified (v8) |
| `experiments/baselines_param/bp_fit.py` | `33f99c2582f88f8215ca9ee654109410a3cc2f91c245f72e0f5c9fb17af95588` | imported (tracing); modified (v8) |
| `experiments/baselines_param/bp_fit_e1.py` | `d0cf991687cafeb65e6e8fc629120608bdb97b6cd0de93529007345945db7755` | imported (tracing); modified (v8) |
| `experiments/baselines_param/bp_paired.py` | `a0bffb67b4de77a7e17933c9ab7a1dd6ec79c3943944998a0f31b4c0fbcb4432` | imported (tracing); unchanged |
| `experiments/baselines_param/bp_paired_e2.py` | `be9c190fa0c22ff7aa09fab8fb5c1c1be9ba4dda17f9cc370e59742579d2b8b4` | imported (tracing); unchanged |
| `experiments/competitors/comp_spectral.py` | `a485eebe9081c295ce4d91cf5e2300a287c0aa99741170188d8d6aaba81a68b1` | imported (tracing); unchanged |
| `experiments/competitors/comp_summarize.py` | `3296bfe723d697e0aa996e9e99187e461eceb741ff866aec27717f22ee5d3e4a` | imported (tracing); unchanged |
| `experiments/competitors/gw_percettivi/gp_common.py` | `3f58957396ec135dce1c85aca0d5954edf8814d4e3ad5a9c2d6f5a83630f018a` | imported (tracing); unchanged |
| `experiments/competitors/gw_percettivi/gp_gw.py` | `d64f04401d25f176dc927894f960e81e936b523c0da581813e0fd90dce2895c4` | imported (tracing); unchanged |
| `experiments/competitors/gw_percettivi/gp_percettivi.py` | `dad7542ae75a3babffc6f8166ae59dd4834394123ba90f8abb90d0b3a4933b24` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_common.py` | `deeb13ed5e755ff3f591518f26e08577d3172b873744504711ba858120df84ab` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_landmarks.py` | `da5096451e981325c9c7049d09098b5f21523e6117f33a5e46a7491d84b62301` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_metrics.py` | `75293276c3a07f7b70b324859527a32f19f43623e64f7d1fd68ab6eb59981eda` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_noise.py` | `6f16ac05c8cc71298508988062de5ddac85d14ad2d3caad2d127247010fac4c0` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_noise_detect.py` | `063ca84b315c44925fa2357ead410a10be2e199702f44427f31968d6585bebb9` | imported (tracing); unchanged |
| `experiments/competitors/protocols/pr_run.py` | `dffbae45ada9f2a26628f4e0b4761ea6563fa3b26c9a3ad485993f9530377238` | imported (tracing); unchanged |
| `experiments/competitors/ulrssm/ulr_common.py` | `16ac87192ef08ad8a37939b4140acc8338db0385d9bc963a7239240cb476295b` | imported (tracing); unchanged |
| `experiments/competitors/ulrssm/ulr_eval.py` | `7544cca6ab53b8d1b967b03a110bb2813fa6352e58b6d8da470750e48b18e499` | imported (tracing); unchanged |
| `experiments/diagnostics/d3_e2.py` | `42b962a432fa9f219cbe754f44c41da11a3b2a3143cb4a5262ff68a4d9c23542` | imported (tracing); unchanged |
| `experiments/diagnostics/d3_head.py` | `a3161d56513fc5dba6b4cd10e8884ac1f5788f6eb6884bf020b0d7707410754d` | imported (tracing); unchanged |
| `experiments/diagnostics/d3_pools.py` | `9dc12cb1297e0bc2dabd5cf82fe1f9725853f41e33a8f10acbd595f55337303b` | imported (tracing); unchanged |
| `experiments/diagnostics/d3_stats.py` | `573aef82d60feb7722dafa031c2ea268bf64f35dd20efe5b2124d8e322a6fcc9` | imported (tracing); unchanged |
| `experiments/diagnostics/diag.py` | `399882d0e81b4f1e7458bb0e8bd77777cf42ad8b8847b716d667a2a11f43af4d` | imported (tracing); unchanged |
| `experiments/diagnostics/g0_teacher.py` | `d50e76ca6452cd38b92d9a0f547da2e7edcb9a678900d02bfb42b5b029144832` | imported (tracing); unchanged |
| `experiments/distill/teacher_labels.py` | `6b338d5de7d50987ddd08ab5ad3c8a91df0ba6957be64d4c3506f11a8499844d` | imported (tracing); unchanged |
| `experiments/evidence/e1_factorial/e1_calib_ugt.py` | `cc53db872a1ecc47f751e58677fd489d5684525bbe9598dbf6c19e11cd17aa72` | imported (tracing); unchanged |
| `experiments/famos/famos_common.py` | `6c7b95c2ed19e4f9259f828b120a7fadfa8017727b66d4525505531ca3c88430` | imported (tracing); unchanged |
| `experiments/full_matrix/fm_compute.py` | `b0dad61c47ceb9328df018a77893410b9dbc0e5f4e24e87fb167f959f441c0af` | imported (tracing); unchanged |
| `experiments/full_matrix/fm_eval.py` | `9101b3f9585dc337fd3d67cc5a8bb08146b4d32bd0409c50f52f2ccd21981770` | imported (tracing); unchanged |
| `experiments/ict/ict_summarize.py` | `9d1d7cf783361e9568ddc621a698b239f3ecffc093ccc52d2b9a848d50ba7776` | imported (tracing); unchanged |
| `experiments/indomain/ir_simicp.py` | `c853ffbdec5469cff5a677facce6c1a443cda00e1906bb82c556932a85197ffa` | imported (tracing); unchanged |
| `experiments/indomain/ir_template.py` | `4f9060820f9f4da48ac1bbbeacb5d3d64bd8e6ee06201fca6de561a76f110416` | imported (tracing); unchanged |
| `experiments/multiface/ws3a_common.py` | `f85f284010088abf803cf408eaee611a9a5ba3d5e1c8fb3b8958b22b4c733568` | imported (tracing); unchanged |
| `experiments/multiface/ws3a_perceptual.py` | `99632c31a6b80f654a93c5ce329da069cde6ce36c42e3eabf5904e054e53767f` | imported (tracing); unchanged |
| `experiments/multiface/ws3a_render.py` | `ea499a94184913b8d7d76648b6f9d4b0e870e56e1eff8907e520834a96b338b6` | imported (tracing); unchanged |
| `experiments/zs3dmm/dev_fs_summarize.py` | `3fbd8e9f419180ced32fcf1762a88e4d5c7829e4e71fff7910c4220bbb25fef1` | imported (tracing); unchanged |
| `experiments/zs3dmm/gnm_model.py` | `3e678f7a4c1cb80f85c76bb8d6444b4e5da10b541deeafa11f32cd7e685b187b` | imported (tracing); unchanged |
| `experiments/zs3dmm/hifi_model.py` | `a6e71c53d65eee56d5941c75b7f62a71b287fe04ac28229f9629fa38fe5a5802` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_arcface_render.py` | `9c59232044085fd4f8e2fae3ee71cdee2ab6f0b335781bd81409348bf90b9857` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_arcface_summarize.py` | `6d1b90749696c660a94306e10d31b8c4159cfd2edf1668a31e30041c5e60a191` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_arcface_vs_scale.py` | `0a9a680b6d348ef89b5cd57b64668e5316035123ced6662ec7350fa364b8bf78` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_expr_summarize.py` | `b543d01b4c8c4c720459cf94b45c65ef13f929884e167cb5974ada4a445325ac` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_stage.py` | `6cac25ee537ee9169e5b64fc03c1ee8795d616604d6226b56c8d53524ecfc21c` | imported (tracing); unchanged |
| `experiments/zs3dmm/zs_summarize.py` | `f19456ad9abea0ba2095cd43a14c341bb9db67e5fd33931ddf060bff344517cd` | imported (tracing); unchanged |
| `diffusion-net/src/diffusion_net/__init__.py` | `5849f836a4a95db7a36d432fbea8c35203521249d77af134f8792ff674ac2be4` | diffusion-net clone at commit b1019b0 (tracing); new in the table |
| `diffusion-net/src/diffusion_net/geometry.py` | `2663a9665e6d57f49fd56b6ae8075e43b7c5aa74c3b825ac7f28f114c71cf090` | diffusion-net clone at commit b1019b0 (tracing); new in the table |
| `diffusion-net/src/diffusion_net/layers.py` | `e593676dc7732ec9aca5adb5a1f1fed5301a901c3ef0e498e74333118ba79f17` | diffusion-net clone at commit b1019b0 (tracing); new in the table |
| `diffusion-net/src/diffusion_net/utils.py` | `4d22ce294f67f6dac71aaaa3c3a8da0093728903f71ee0bc416dfa47e43d1099` | diffusion-net clone at commit b1019b0 (tracing); new in the table |
| `faceBench/facebench/__init__.py` | `cde107bb77aebf02d40f890d76d6b096e0b33392c89e8bd8ac1ff639595669e8` | imported (tracing); unchanged |
| `faceBench/facebench/config.py` | `520fd812731a9ba49379ba5d4d67b4e369e506f35811cfb939fa6fdd1ec0f592` | imported (tracing); unchanged |
| `faceBench/facebench/corrector/topology_consistency.py` | `d84476f2764659b5827568cc6f4e746c02b946fc8006c04799027ffeea27c976` | imported (tracing); unchanged |
| `faceBench/facebench/corrector/topology_utils.py` | `5217023cd53f7d2b04422a5c490d2f16661ebf69b3302f755ee89c3612bf2fd7` | imported (tracing); unchanged |
| `faceBench/facebench/correspondences/chamfer.py` | `2cbe0ab0a70e8f497941e1fd52af8ce254a655c025f37aed1f27bdc860abbea1` | imported (tracing); unchanged |
| `faceBench/facebench/correspondences/identity.py` | `67187265334856b131a31b1555836880fef4cf56cb3dcfc0bf0970901433591c` | imported (tracing); unchanged |
| `faceBench/facebench/distances/landmarks.py` | `d3333cb9002940d7e6377302746a71554539371fb9713b3803031c9c897e344a` | imported (tracing); unchanged |
| `faceBench/facebench/distances/p2p.py` | `d8717476b9658d39ffd87a7b905701b754196c490a2b2de8696927517d7753da` | imported (tracing); unchanged |
| `faceBench/facebench/distances/p2tri.py` | `9ee6da144e1b9914c6aae39410720c87c3dce2d5a448ebc62d998fec57ccb9b2` | imported (tracing); unchanged |
| `faceBench/facebench/mesh_croppers/point_based_cropper.py` | `c0d2cfeb768e5116c7d8ac1a85adc5a2eaeb47788d5844d3de3d725305e584d0` | imported (tracing); unchanged |
| `faceBench/facebench/nonrigid_aligners/landmark_elastic.py` | `e38207afbbba21ae9676381eccf58eaa7d3cfc46f2cd93a258ce716340a704bc` | imported (tracing); unchanged |
| `faceBench/facebench/nonrigid_aligners/nonrigid_icp.py` | `1ee2d391a9da17970dde2d48373ebdd2d63c61454db2379ff6e33ea463351682` | imported (tracing); unchanged |
| `faceBench/facebench/rigid_aligners/icp.py` | `1b0a429633d496a11d444a45bb243ac9e6c077d37f35694c19d37ad9bc242454` | imported (tracing); unchanged |
| `faceBench/facebench/rigid_aligners/landmark_based.py` | `fd2a9141415489cfcd58e7cbd7dc5a7cfc129e8905324a3e482914574f81ae25` | imported (tracing); unchanged |
| `faceBench/facebench/utils/pipeline.py` | `985212baaed7763c51fcf261b16e95d565a26e9b2eeea8e802c024e1287b4bfb` | imported (tracing); unchanged |
| `faceBench/facebench/utils/utils.py` | `a981a9e871cd671a530abfda330888c9567535b1d3cd5f8b3c09d919b7b4c373` | imported (tracing); unchanged |
| `faceBench/facebench/utils/warnings.py` | `6deeb01f2c9d6de66fdfc5e84e6c73a78105bba0d2bf1a22fc3911279237edd5` | imported (tracing); unchanged |
| `faceBench/facebench/visualization/correlation.py` | `e8c24f75ef28418e6a1183f51962eda4f964b8b4632f8c5202c6610de04f4544` | imported (tracing); unchanged |
| `faceBench/facebench/visualization/heatmap_plain.py` | `9101f316176f9a42125162a5c988941f2cc9558e902f9f9695ae2e8829a39acc` | imported (tracing); unchanged |
| `faceBench/facebench/visualization/results_table.py` | `79a253b07e7688356c947c670dce8e21aa94074fc30ec8dc9ac1c2809fb59a0e` | imported (tracing); unchanged |
| `faceBench/facebench/visualization/space_heatmap.py` | `f1c10d95d3d3cb33aad8ebb5d96e8f751d27c2295e9b7729645436ad3b5cc398` | imported (tracing); unchanged |
| `faceBench/latentVSpipeline/mesh_npz_utils.py` | `abaf9cba9a129d4d4526e98c5a4b7b67dfe4479a73dd079bf07826e9cd4063d8` | imported (tracing); unchanged |
| `faceBench/latentVSpipeline/run_facebench_remesh.py` | `c9bca1ae48703b12892064167e0103817b98edf4752bb934b46175626848eaca` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/autoencoder/dataset_gtready.py` | `fd271dcf8a649f5a2c99c88bf9da50ebab443b8028d4ebb6c7ac258622480638` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/autoencoder/diffusion_autoencoder.py` | `7dfb5dce2b75634b2b0a8c7eacfd2069b24de1d079757145f3d12269bb938ad4` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/autoencoder/latent_loss.py` | `78568fd16956449fb0839b564b2d55ab82b934de24b8689f5d336fbeed67dc71` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/autoencoder/path_setup.py` | `7c67b6b36edc3e5e3ee8d8e102a59b580e2b38d9f704aa5f397e783117677811` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/intrinsic_utils.py` | `c1b9254dbd84cc40dac6f141fceb62a7a56644b85bb79d0da7c34a014c630c34` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/perturbated/compare_model_vs_chamfer_rankings.py` | `51a87d6e78c3ea63eb69d35b3e547558b17d1bf87c3ec377df6bffc045a9fcc3` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/perturbated/compare_model_vs_chamfer_topology_breakdown.py` | `71047c56f613bd1257b60758f0f81f32ac40b4fabd297adc97394f3a8c8fab75` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/__init__.py` | `9c7ced11ac713b9a9642ae563e3ad74d4e697c82f241b7881e0fd055b393cad5` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/data_utils.py` | `02fb657182568536d834ee7fef2cea862aca38582debc00d5200a14063d56b61` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/eval_utils.py` | `a26133f7160934be1e8e2a65dfd9b255912632b2f9a107dd9983298e2eaeb4db` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/model_helpers.py` | `497e9c6796e27259c1921ab6ed018a2dba09a4f29bddfe9ed31100db31943c53` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/noise.py` | `7a788155cfd6de5855a7c65d8becec3d61b5eddc19d9872162e25e5d0b70e646` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/paths.py` | `a84e2757c2e91a60cea795e70fbebe445e78accc1c13c809067bf17b0d78da7a` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/posthoc_runner.py` | `31bb97966774610d79e5b829681bcc1f87aa098ae1f33a35d408a05c07a96c31` | imported (tracing); unchanged |
| `face_embedding/gt_encdec/remeshing/intrinsic/robustness/train_runner.py` | `7623c0b35a65279e99cfcad04a2e6ffd5969a789afaeb0bd4e00364e644de6a8` | imported (tracing); unchanged |
| `v2_work/genflame/flame_model.py` | `226e5d98a00884aa4f47ed930a76f6524d32c2b13dcaef96a1afdfe22de35486` | imported (tracing); unchanged |
| `v2_work/genict/mesh_ops.py` | `c5efce43e2c6c2993d946ad18606ee4ecdb590697f4315bbbb91e6881d02c572` | imported (tracing); unchanged |
| `v2_work/phase0/measure_distances.py` | `8f448fa335a15e32cd157034bb14232985d966053d8caced6c967167ee5c994f` | imported (tracing); unchanged |
| `v2_work/phase0/perceptual_embed.py` | `d91b048631b4c77a919e1471842b0d6dc5db77471e4b74f5f5211e592b36dd4e` | imported (tracing); unchanged |
| `v2_work/phase0/render_mesh.py` | `be1c643a67be190193d3453a610bba4375097aa86f7c68ebbc50202d34272fce` | imported (tracing); unchanged |
| `v2_work/potential/areanorm_operators.py` | `511d0a52758b91c4948cfbdb7c53ad68854b4e1cec5351f23c779ee15c96008f` | imported (tracing); unchanged |
| `v2_work/potential/potential_operators.py` | `caddf7bc244e3f6b2c28145017e8ed2f7e82e351e55372d62834400a92110c87` | imported (tracing); unchanged |
| `v3_work/canonical_gt/cgt.py` | `2739f59aaf7954055efcbb39df104c9c4f99ca89af898a63026a7aeec5d3b20e` | imported (tracing); unchanged |
| `v3_work/canonical_gt/methods.py` | `dd9fc773ed4ccd4bf1344995ebb12e3351bb3a38552f94cad7ce468692dd91ff` | imported (tracing); unchanged |
| `v3_work/canonical_gt/train_fr_sr.py` | `7b488063e3f07bedc3678ccf86f8d36d8d186a29cffb89cd084e4e476531c811` | imported (tracing); unchanged |
| `v3_work/mm/__init__.py` | `cd66ae62e1baeaa19a4efef44a93b4daa20301de673409562fc6edd5c05c5bd3` | imported (tracing); unchanged |
| `v3_work/mm/loaders.py` | `2c25c0b97573bb7bb9c7773a4652cb8f0c71d793ce89d66a37c4c599a3d330cd` | imported (tracing); unchanged |
| `v3_work/mm/model.py` | `b0bb23301914ae8d1c33126d76c801b868e4d7c831489a902175fc0e5cd0c157` | imported (tracing); sha at the frozen commit `<commit>` (v9) |
| `v3_work/stream/sources.py` | `9fe85112f7ded28d64d12bfe773a67943b43d4b9288bccdf2fcd955ef809290c` | imported (tracing); sha at the frozen commit `<commit>` (v9) |
| `v3_work/trainer/area_v3.py` | `8d50f9b98ba2013f6261a169c6e3e09d2fb399baec59380bb569b69421b9f63e` | imported (tracing); unchanged |
| `v3_work/trainer/common.py` | `03b9e5c5dc8a1b47eb883f86b812772314d3443f6f22cc6a5eee301b91ed3d42` | imported (tracing); unchanged |
| `v3_work/trainer/data_v3.py` | `2953a2fc34ee6299dd0b21b58ba95cd63be7535c74b174e96f939943707e7ca0` | imported (tracing); unchanged |
| `v3_work/trainer/eval_v3.py` | `cf9f9d240bc0105ac94b29209037f5a626c537ed462d0ce3a76a448ac04a6613` | imported (tracing); unchanged |
| `v3_work/trainer/factorized_v3.py` | `c072057606889d744e171264c6c722ba7f1fdf61bc633bc938987061201776cd` | imported (tracing); unchanged |
| `v3_work/trainer/global_v3.py` | `408ac38d549784469c463215c27ed6253534f2b09e402fbbc50873f7306edfdb` | imported (tracing); unchanged |
| `v3_work/trainer/losses_v3.py` | `6598e5e5098b9d1a24d1bb143e1fcaa2008e1b778b952ae60a0341470f14f387` | imported (tracing); unchanged |
| `v3_work/trainer/model_v3.py` | `468024b48f58a8df14612d1d3a6be0871e39135ad693cc2e9c3dd53c02e30248` | imported (tracing); unchanged |
| `v3_work/trainer/tools/fact_paired.py` | `cb37bf32916237077069157d8c3ac79c2838b6a85fcbebdb639b8419b2fe709a` | imported (tracing); unchanged |
| `v3_work/unified_gt/domains.py` | `1447b777f48d6df428ddc031336628e7a377fe40399c571325ebb7d8b54b7383` | imported (tracing); unchanged |
| `v3_work/unified_gt/eval_methods.py` | `9d27233ec18a0dca758429105d4092d6d543e0f3d6c7579420a9c1272214432e` | imported (tracing); unchanged |
| `v3_work/unified_gt/shapes.py` | `3db8dca67eab92510c5a197a9db0a938b6d955effc56df87f5a4c44e11f63aa4` | imported (tracing); unchanged |
| `v3_work/unified_gt/train_gt.py` | `c8290adcc639fdf5596f1476f1ce30c65576b807b86906c65b78a2db0d153850` | imported (tracing); unchanged |
| `v3_work/unified_gt/ugt.py` | `2cfbad40a815c8fc81ce4b46b4a13686d0e7f0024e1a86fe335431f946bbb340` | imported (tracing); unchanged |
| `experiments/ava256/ava_calib.py` | `a56bf34b4eaeb37f899bbbfa4e4fd2680af82be5522d92deb66da9dbfa215897` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/ava_freeze.py` | `520c002858619f2be5a2bb735c33a4663555230fc87e7b1ac34bc0c9c2c590ca` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/conf.sbatch` | `1edfcbc8dd6d35dc2ce78687467f8930c6a563ac9ac683e4fc7e8ef4858c2607` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/conf_shakedown.py` | `7200469a37ef90a67022b2a18d2840a876471a201f9974ef305e8ac4c71014fe` | fixed list (not a module, or outside the tracing); modified (v8) |
| `experiments/ava256/conf_worktree.sh` | `e20482f996dd9d9b1c234d1b9656df9ac3bcfa085c63ef06e4c4e11e57d926e7` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/spec/ava256.json` | `36100e6187c3360d86071245ac6e816905a3de479085cd4ed836f811e1809a8f` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/spec/hifi3d_det.json` | `5b12b58f255118c8748ed923edec9cb2e0c03108423be362b0deb47612c760ea` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/spec/hifi3d_full.json` | `d892d0dd3a491ee91a394798c2b71245a974b634865b8ec09c51ff3733c91fcc` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/ava256/spec/hifi3d_trace.json` | `3d3c1a2fb662ef0b125f2157d652e565664cc60f1166f8a8d32982fb573f07b7` | fixed list (not a module, or outside the tracing); unchanged |
| `experiments/zs3dmm/zs_embed.py` | `195b189111fe91cb6ea5b02826e5cede87815bbe7bf8e861d7d91cb5dd3d6cf8` | fixed list (not a module, or outside the tracing); unchanged |

**ULRSSM (v6)**, outside the repo or not code, checked by `conf_desc.py` before the computation:

| Item | Value |
|---|---|
| clone `~/ext/ulrssm` (official repo, MIT) | commit `0625cbcbb7cd007893dd665b21ef55b275563472`, no modification (`git status`) |
| `experiments/runs/competitors_ulrssm/faces_xyz/final.pth` (final checkpoint, sha256) | `c9c6b674195e7f770c447170eadd78746b3a4efb92e746d408a36ce6320aae6f` |
| `experiments/runs/evidence/competitors_new/ulrssm/selection.json` (sha256) | `94f6f065083490da4b2067fefb855036b135ea141484c7052ad25ee08d8137ae` |

### 11.2 Acceptance test on HIFI3D (v3, same code, no Ava-256 data)

HIFI3D goes through the SAME `--spec` path as Ava-256 (`conf.sbatch`, specs `experiments/ava256/spec/hifi3d_full.json` and
`hifi3d_det.json`, which differ from `ava256.json` only in the data: subjects, frame, GT, T1 seed 990708, development
columns, 8% subsample for the detector). Comparison with the development results already in git
(`conf_shakedown.py`). **Tolerances, written before running** (`conf_shakedown.TOL`):
- 0 (equal): render (pixels), cameras, 2D points of the detector, fallbacks, landmark indices, labels, keys, R6
  block, row counts;
- 1e-12: Spearman, delta, CI and p of the evaluator against `full_matrix` and `protocols` (same inputs, only the
  order of the rows changes);
- 1e-4 mm: recomputed geometry (landmarks, `D_mm` of the protocols, matrices and templates of blmm, fit B), the limit of the
  development check `pr_noise.check` (REALY <= 1e-4 mm);
- 1e-4: Spearman and delta with the detector against `noise_landmark` (they depend on the recomputed geometry);
- 1e-9 relative: scalars of blmm (cs, L_d, cs_ref); K0 of the head: 1e-6 relative (Sec. 10).

**Outcomes** (13 October; outputs in `experiments/runs/evidence/ava256_conf/shakedown/<passo>.json`; job 1071283 on `<host>`,
1071286 on `<host>`, 1071285 on `<host>`, 1071673 on `<host>`, final comparisons with the code of Sec. 11.1
in job 1071672):

| Step | Comparison | Maximum measured mismatch | Tolerance | Outcome |
|---|---|---|---|---|
| `gate` (24 renders) | png, cameras, 2D points, fallbacks against job 1071153 | 0 pixels, 0 px | 0 | passes |
| `det` (600 meshes) | render, 2D points, fallbacks (1 out of 600, `noisy`), back-projected landmarks | 0 pixels, 0 px, 0 mm | 0 / 1e-4 mm | passes |
| `det` | `D_mm` of the 4 protocols on the 11,880 pairs of the subsample | 0 mm | 1e-4 mm | passes |
| `landmarks` | indices 7 / 68 / 85, region labels, prep (L68, K85) | equal, 0 mm | 0 / 1e-4 mm | passes |
| `eval-full` | 54 + 72 Spearman and 14 + 14 deltas (R1-R5b, two seeds) against `full_matrix` step `common` / "failed NICP = maximum distance"; 24 Spearman of the protocols and R7 against `protocols` | 0 (rho, CI, delta, p, rows) | 1e-12 | passes |
| `eval-det` | 24 Spearman of the protocols with the detector and 3 deltas NoW metrical - non-cal. d_F s1234 against `noise_landmark` | 0 | 1e-4 | passes |
| `blmm` | scalars of 700 meshes, L_d, cs_ref | 4.0e-15 relative | 1e-9 rel. | passes |
| `blmm` | R of the NICP on template mm and cs (600 registrations) | 0 mm | 1e-4 mm | passes |
| `blmm` | ICP + Chamfer mm / cs (1,000 pairs), per-pair NICP mm / cs (100 pairs) | 0 / 4.0e-14 / 1.2e-10 / 4.1e-5 mm; same failures | 1e-4 mm | passes |
| `bp` on `<host>` (development node) | region, preregistered fit, variant B without crop and with crop (beta, `D_vb_fr`, `D_vb_sr`) | 0 | 1e-4 | passes |
| `bp` on `<host>` | the same | region equal, preregistered 1.7e-8; variant B: beta 1.4e-2, `D_vb` 1.6e-3 mm | 1e-4 | **out of tolerance** |
| `head` | block (X, subjects, labels, G) against `d3_stats.build_sources`; K0 (c, alpha / alpha0) against `d3_e2_heads.csv:21, 31` | equal; 0 relative | 0 / 1e-6 rel. | passes |

- Variant B of the fit depends on the CPU: same code, same development node = mismatch 0; on another CPU the correspondence
  search amplifies mismatches of 1e-8 of the initial fit up to 1.6e-3 mm (two development runs also
  differ: `time_e2.npz` against `fit_e1.npz`, beta up to 8.8e-3 on FLAME). The tolerance is not widened: on
  Ava-256 fit B (descriptive) runs on the `<host>` nodes (Sec. 7, Execution 3), where the acceptance test passes; the out-of-tolerance
  outcome on `<host>` stays recorded (`shakedown/bp_<host>.json`).
- The acceptance test does not touch Ava-256: HIFI3D spec, HIFI3D GT and results already in git. The outcomes of the rules on HIFI3D
  (seed 990708) are in `shakedown/hifi3d_full/conf/rules.csv` only as a check of the code: they are not new evidence and
  are not read.
- Not acceptance-tested in v3: `blmm_pairs.py --spec` on all pairs (the per-pair functions were tested on the view from the
  spec, not the loop, which does not change); the "REALY not applicable" branch of `conf_protocols.py` (on HIFI3D the map
  exists). The embedding and the descriptives outside `conf_eval.py` are acceptance-tested in v4 (below).

**v4 acceptance test: embedding and descriptives** (13 October, spec `hifi3d_full.json`, same path as Ava-256: steps
`embed-stage`, `embed`, `desc-*`, `desc-eval` of `conf.sbatch`). Development references already in git or on disk: the
embeddings of `form_hifi` (A100, `<host>`) and of the NON-evaluated pool of D3, the columns of `full_matrix`, `protocols` and
`competitors_new`. **v4 tolerances, written before running** (`conf_shakedown.TOL`, comment in the code):
- `embed_abs` 1e-4: Z = [s, u] and distances d_F (mm), d_P recomputed; Spearman and CI with `spearman_geom` 1e-4;
- `desc_rel` 1e-4 (relative): eigenvalues, HKS, WKS, varifold Gram recomputed (`fm_varifold.py` measures 1.2e-5 between two
  devices);
- `geom_mm` 1e-4 mm: same-topology ICP + Chamfer and GW recomputed;
- `perc_abs` 1e-4: ArcFace (1 - cosine) and perceptual metrics recomputed; ArcFace crop (calibration of the detector) and
  keys: equal (0);
- reading (`desc-eval`): 1e-12 (`num`) on the columns with the same development inputs; 1e-4 (`spearman_geom`) on
  the recomputed ones (varifold, spectral, ArcFace, estimated size, ICP on the same-topology rows), 1e-3
  (`p_geom`, one replicate out of 1000) on their p values; rows equal (0).

Outcomes (job 1071702 operators on `<host>`; 1071703 embedding on L40S `<host>`; 1071731 varifold on L40S
`<host>`; 1071723 spectral, ICP, ArcFace, GW, perceptual on `<host>`; 1071724 reading and comparisons on
`<host>`; outputs in `experiments/runs/evidence/ava256_conf/shakedown/{embed_l40s,desc,desc-eval}.json` and
`shakedown/hifi3d_full/{embed_l40s,desc}/`; v5: the outcomes of the embedding on L40S moved to `embed_l40s`, unchanged):

| Step | Comparison | Maximum measured mismatch | Tolerance | Outcome |
|---|---|---|---|---|
| `embed` | Z of the 600 meshes of `form_hifi` (s1234, s2345, C3M e123) and of the 1,000 of the pool of D3 (s1234, s2345), L40S against A100 | 6.3e-4 / 7.2e-4 / 1.2e-3 (C3M); pool 6.5e-4 / 7.7e-4 | 1e-4 | **out of tolerance** |
| `embed` | cal. d_F, non-cal. d_F, d_P on all pairs (179,700 and 499,500) | d_F 0.057 mm, d_P 1.1e-3 | 1e-4 | **out of tolerance** |
| `embed` | Spearman and CI (nocrop, crop, all_cross; GT FR and SR) of the 9 distances, rows and replicates of `conf_eval` | 4.3e-4 (C3M, crop, SR); seeds <= 2.1e-4 | 1e-4 | **out of tolerance** |
| `desc` spectral | eigenvalues 1-100, HKS, WKS of 600 meshes against `competitors_hifi3d/desc_spectral.npz` | 7.9e-10 rel. | 1e-4 rel. | passes |
| `desc` varifold | Gram 600 x 600 against the shards of `bp_varifold.py` + the crop rows of `fm_varifold.py` | 2.7e-7 rel. (bit-for-bit identical in two runs on L40S) | 1e-4 rel. | passes |
| `desc` same-topology ICP | 29,700 pairs x 2 modes against `full_matrix/icp_same` | 0 mm (mm), 6.5e-14 mm (cs); 0 failed | 1e-4 mm | passes |
| `desc` ArcFace | Z, E, camera, crop against `g0/teacher/hifi3d` (frame check: `x180`, as expected) | 0 | 0 / 1e-4 | passes |
| `desc` GW (subsample: first 12 subjects by id, 72 meshes, 1,980 pairs) | D_fr, D_sr against `competitors_new/gw/euclid_128_cgw2` | 0 / 8.8e-7 mm | 1e-4 mm | passes |
| `desc` perceptual (same subsample, 2,556 pairs) | D_fr, D_sr of the 4 declared variants against `competitors_new` | <= 2.7e-7 (fr), <= 4.5e-5 (sr) | 1e-4 | passes |
| `desc-eval` | 782 Spearman (with CI) and 1,602 deltas (`vs_nostro`, `scala_allineamento`) per reading against `full_matrix` (masked = `common`, confirmatory = "failed NICP = maximum distance"), 15 groups | 0 (same inputs); <= 5.7e-6 and p 0 (recomputed); rows 0 | 1e-12 / 1e-4 / 1e-3 | passes |
| `desc-eval` | 64 Spearman of the protocols (8 groups, per-perturbation ones included) against `protocols/spearman.csv`; 160 point rho of GW and perceptual metrics against `competitors_new/spearman.csv` | 0; 9.7e-17 | 1e-12 | passes |

- **Embedding out of tolerance: measured causes** (diagnostics, not a criterion; job 1071727, factorized s1234, 600 meshes,
  max |dz|): L40S against L40S with the same operators 4.8e-7 (repeatable); L40S with the development operators against
  development A100 6.3e-4 (the GPU); L40S with the recomputed operators against the development operators 3.2e-4 (the
  operators differ only in the last float32 bit: eigenvectors 2.4e-7, the rest 0); development against development (A100,
  pool of D3 against store, 25 meshes) 2.8e-4, and the K7 check of D3 had measured 5.2e-4 (tolerance at the time 1e-2,
  `results_d3.md:471`). The NGC container has `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` (fp32 multiplications in TF32): it is the
  probable cause of the mismatch between the two GPUs, not isolated (the effect of the GPU was measured, not that of TF32 alone).
  The 1e-4 tolerance was therefore below the reproduction noise of the
  forward pass already known in development. The outcome on L40S stays "out of tolerance" and is recorded. Effect on the readings of the
  acceptance test: Spearman <= 4.3e-4. v5: on Ava-256 the embedding runs on A100, with the acceptance test and the tolerances below.
**v5 acceptance test** (13 October, decisions of the lead author; outputs in `shakedown/embed.json`, `shakedown/hifi3d_full/embed/`,
`shakedown/eval-full.json`, `shakedown/eval-det.json`):
- **Embedding on A100.** v5 tolerances, declared BEFORE the acceptance test (`conf_shakedown.TOL`, `embed_*_v5`): Z 1e-3 (about
  3.5 times the development A100-against-A100 noise, 2.8e-4); d_F (cal. and non-cal.) 0.1 mm (1e-3 on s = log S, S ~ 100
  mm); d_P 1e-3; Spearman and CI 1e-3. The v4 tolerance (1e-4) was below the known noise; the v4 outcome on L40S stays
  recorded as out of tolerance (`shakedown/embed_l40s.json`). Embedding redone with the same operators as the v4 acceptance test
  on A100 (`<host>`, job 1071933; comparison redone with the final code in job 1072069):

  | Comparison | Maximum measured mismatch | v5 tolerance | Outcome |
  |---|---|---|---|
  | Z, 600 meshes of `form_hifi` (s1234 / s2345 / C3M e123) and 1,000 of the pool of D3 (s1234 / s2345) | 3.4e-4 / 3.0e-4 / 6.1e-4; pool 3.7e-4 / 4.7e-4 | 1e-3 | passes |
  | cal. d_F / non-cal. d_F on all pairs | 7.4e-3 / 0.026 mm | 0.1 mm | passes |
  | d_P on all pairs | 4.5e-4 | 1e-3 | passes |
  | Spearman and CI (nocrop, crop, all_cross; GT FR and SR) of the 9 distances | 4.3e-5 | 1e-3 | passes |

- **Evaluator with m = 9** (`conf_eval.py` without R4 in the family): `eval-full` (72 + 54 Spearman, 14 + 14 deltas with
  R4 descriptive, 24 Spearman of the protocols and R7) and `eval-det` (24 Spearman with the detector, 3 deltas) redone: mismatch
  0, rows equal (jobs 1072069, 1072070). The outcomes of the rules on HIFI3D (`shakedown/hifi3d_full/conf/rules.csv`, 9
  hypotheses per family) remain only a check of the code.
- Deleted after the acceptance test: the operator cache of HIFI3D (`datasets/V3_OPS_CACHE/conf/hifi3d_full`, 16 GB).

**v6 acceptance test** (13 October):
- **ULRSSM**, tolerance fixed BEFORE the acceptance test (`conf_shakedown.TOL["ulr_rel"]`): for each of the 4 readings, maximum
  mismatch / median of the compared development distances <= 1e-3 (the point-to-point map is a discrete argmax on
  features computed with recomputed operators); same meshes and failed pairs. Declared subsample: the first 12 subjects
  by id (72 meshes, `desc.subsample_subjects`), same view from the Ava-256 spec, L40S (`<host>`, job 1072196):

  | Reading | Pairs | Maximum mismatch | Relative to the median | Outcome |
  |---|---|---|---|---|
  | `pair_fr` (mm) | 2,376 | 2.1e-3 mm | 3.5e-4 | passes |
  | `pair_sr` (mm at CS_ref) | 2,376 | 2.8e-3 mm | 5.0e-4 | passes |
  | `tpl_fr` (mm) | 2,556 | 1.8e-3 mm | 2.9e-4 | passes |
  | `tpl_sr` (d_P) | 2,556 | 3.0e-5 | 3.2e-4 | passes |

  L40S reproduces within tolerance: the GPU constraint stays L40S. Reading (`desc-eval`, development plug-in): 24 point
  rho of the 4 readings (nocrop, crop, all_cross; FR and SR) against `ulrssm/faces_xyz/spearman.csv`, mismatch 8e-17.
- **All comparisons redone** with `fm_eval.py` of the regenerated matrix (`<commit>`) and the new `full_matrix` (jobs
  1072542, 1072543): `eval-full` and `eval-det` 0; `embed` (A100) within the v5 tolerances; `desc` unchanged; `desc-eval`
  782 Spearman and 2,190 deltas (now also against the plug-ins) at 0 on the same inputs, <= 5.7e-6 on the recomputed ones, rows
  equal. The re-reading of job 1072197 had used an intermediate working copy of `fm_eval.py` and is superseded.

**v7 acceptance test** (13 October):
- **Checks A-D** (`conf_shakedown.py guard`, run from a worktree at commit `<commit>`, node `<host>`, job
  1073352; `shakedown/guard.json`): 13 cases out of 13 as expected. `verify` passes on the clean worktree at its commit and
  fails with another commit, with a modified tracked file (and passes again after the restore) and on Ava-256
  without `CONF_FROZEN_COMMIT`, before reading any data. `conf_run.py` exits with 0 if the modules are equal to the commit
  and with 3 against an earlier commit in which `conf_common.py` was different. `host --role bp`, `conf_head.py fit` and
  `conf_desc.py arcface` fail on the wrong node, `host` passes on the right node (copied spec). `guard_overwrite`
  (head already written with `freeze`) and `check_host` (head from another node) reject.
- **Tracing** (spec `hifi3d_trace.json`, worktree at commit `<commit>`): all steps of the Ava-256 chain on 3
  subjects, with `CONF_FROZEN_COMMIT`. CPU steps on `<host>` (job 1073353; nodes of the tracing spec on that
  node, `gate` excluded), embedding, varifold and ULRSSM on A100 (job 1073354), head, evaluator and descriptives (job
  1073355). 127 modules, no mismatch from the commit. The K0 of the head is not read here: the head runs outside
  `<host>`, as the tracing spec requires.
- **Numerical acceptance tests redone from the worktree** at commit `<commit>` with `CONF_FROZEN_COMMIT` (jobs 1074450, 1074451):
  `eval-full` and `eval-det` 0; `embed` (A100) within the v5 tolerances; `desc` unchanged; `ulr` within `ulr_rel`;
  `desc-eval` 782 Spearman and 2,100 deltas at 0 on the same inputs and <= 5.7e-6 on the recomputed ones, rows equal. The deltas
  are 90 fewer than in v6 because `pair_sr` and `tpl_fr` of ULRSSM are now undeclared and do not enter the `vs_nostro`.

**v8 acceptance test** (13 October, worktree at commit `<commit>`, `CONF_FROZEN_COMMIT`):
- `guard` (job 1074573, node `<host>`): 19 cases out of 19 as expected. Besides the 13 of v7: `verify` passes with a
  clean copy of the diffusion-net clone in place of the link, **fails with `geometry.py` modified** in the copy and passes again
  with the original link; `conf_head.resume` skips an arm with complete npz and recorded sha and stops with an npz without
  json or with a different sha; `conf_desc.fit_hosts` rejects a fit B written by another node.
- Tracing: 131 modules, no mismatch (above). The step of the perceptual metrics stopped once with a segfault of the
  UCX library at startup (job 1074574, no output written) and was relaunched identically (job 1074990, passes).
- Numerical acceptance tests redone (jobs 1074577, 1074578): `eval-full`, `eval-det`, `embed`, `desc`, `desc-eval`, `ulr` pass
  as in v7 (the fit B outputs of the acceptance test, earlier than v8, have no `host`: allowed only in acceptance tests).

- Not acceptance-tested in v4: GW and perceptual metrics on the 600 meshes (only the declared subsample); the varifold with multiple shards
  (`--shard k/n`, a single shard in the acceptance test); the "ArcFace not applicable" branch (on HIFI3D the frame check picks
  `x180`); the steps of `conf_desc.py eval` with descriptives that have holes (on HIFI3D no descriptive has holes: step
  `own rows` empty).

## 12. Constraints

- A single evaluation per method. No choice made on Ava-256: hyperparameters, checkpoints, c, k, subjects,
  region, views, split. Everything is reported, including missing rows and failures.
- The 56 calibration subjects do not enter any evaluation row. Their GT enters only the head of R6, the geometry
  of their originals also the definition of the landmarks of the protocols (Sec. 10).
- No parameter of the render or of the detector is retuned on Ava-256 (Sec. 9.1).
- The tools are extended to Ava-256 BEFORE the freeze (v3 and v4, Sec. 11.1) but are not run on Ava-256 before the
  commit of the frozen protocol. Until then the view carries `CONFIRMATORY_DO_NOT_EVALUATE.txt` and the data are
  read-only.
- **Bugs discovered after the freeze (v3).** If after the freeze an error is found in the code of Sec. 11.1,
  **both** versions are reported: the numbers of the frozen code and those of the corrected code, with the diff, the commit
  and the reason. **The frozen version is authoritative** for the outcomes of R1-R7; the corrected one is descriptive and does not change any
  outcome. The same for an error in the data discovered later (both are reported, the frozen one is authoritative).
- **Resumption of the R6 head (v8).** If `head-fit` is interrupted between the two arms, the same step is relaunched:
  `conf_head.resume` skips the already completed arm only if its `head/<braccio>.npz` is complete (it is read) and its
  sha256 is the one recorded in the evidence json (`npz_sha256`, written after the npz); an npz without json, with a different sha
  or unreadable stops the job and the lead author decides (no refit of a completed arm).
- **Crash of the frozen code on Ava-256 (v7).** If a step of the frozen code stops with an error on Ava-256
  (exception, no result), ONLY a minimal correction is allowed, limited to the failing line: a separate commit
  on top of the frozen one, published with the diff, the reason and the error message; the step is redone from a worktree at that
  commit, which must differ from the frozen one only by that line (`git diff`). No other change, no choice
  made by looking at the numbers. If the line lies in the chain of a rule R1-R7 (code of its columns, of their inputs or
  of the evaluator), that rule is **unresolved** (Sec. 8): it is reported with delta, CI and p and stays in the Holm family
  with its p; an affected descriptive is reported with the note. An error that cannot be corrected in one line leaves the
  rule or the descriptive not computed, with the reason.
- Figures: only mean or aggregated shapes, unless Meta confirms in writing for renders of individual people (README,
  Licenza).

## 13. What is NOT confirmatory

- Everything that is not R1-R7 (R4 excluded since v5):
  - R4 and the whole `crop` group (v5: scope choice, the crop is outside the main thesis; reported in full,
    with delta and CI of R4 in the two seeds, in `conf/deltas.csv` with `family` = False, and in the supplementary as a limitation);
  - the descriptives of Sec. 9, including NoW metrical against d_F (Sec. 9.2);
  - the descriptive groups;
  - the other GT of each distance (also NoW original and metrical with GT SR);
  - the d_F of the R6 head;
  - the masked version of the rules (failed rows removed instead of +inf, Sec. 6);
  - the comparisons on the development domains reported alongside.
- A rule not confirmed in one seed is not "recovered" with the other seed, with another group or with a descriptive.
- **FaMoS TEST stays descriptive in the paper.** It does not motivate any choice of this protocol and does not enter any
  rule.

## 14. Pending fields and freeze condition

The protocol is frozen only when the following are fixed:
1. ~~ULRSSM~~: **fixed in v6**, enters as descriptive (`faces_xyz`, Sec. 9, 11.1, 11.2);
2. ~~Hybrid FM~~: **excluded in v6** (not ready at the freeze);
3. ~~Ava-256 embedding~~: **fixed in v4** (`conf_embed.py`, Sec. 7.1, 11.1, 11.2); acceptance test on L40S **out of
   tolerance** and recorded (Sec. 11.2); v5: on A100, acceptance test redone with the v5 tolerances (Sec. 11.2);
4. ~~descriptives of Sec. 9 outside `conf_eval.py`~~: **fixed in v4** (`conf_desc.py`, Sec. 9, 11.1, 11.2).

Fixed in v2 (no longer pending): R7 and the Holm family (m = 10; v5: m = 9, without R4); Gromov-Wasserstein and perceptual metrics (variants
declared in `<commit>`); protocols NoW, NoW metrical, REALY, Stirling (code in `<commit>`, development results in
`<commit>`, detector pipeline in `<commit>`).

Fixed in v3: chain of the protocols with the detector, confirmatory evaluator, R6 block, baselines and fit B with
`--spec`, acceptance-tested on HIFI3D (Sec. 11.1, 11.2); exception for the protocols (Sec. 9); blocking check of the detector and
fallback threshold (Sec. 8, 9.1); versions and sha256 of Sec. 11.

Fixed in v4: embedding of the two seeds and of C3M e123 (`conf_embed.py`), computation and reading of the descriptives and of the
descriptive groups (`conf_desc.py`), acceptance-tested on HIFI3D with the outcomes of Sec. 11.2 (descriptives within tolerance,
embedding out of it), sha256 in Sec. 11.1.
Fixed in v6: ULRSSM as descriptive (code, weights, selection and commit of the clone in Sec. 11.1, acceptance test in
Sec. 11.2); Hybrid FM excluded. **No field remains pending**: the text is ready for the freeze by the lead author.

Then the lead author commits this text with its sha256 and the word "congelato" ("frozen") in the title.

At the freeze (v9): code `<commit>`; worktree at that commit (`conf_worktree.sh`), all jobs with
`CONF_FROZEN_COMMIT=<commit>` (command in `experiments/ava256/FROZEN.md`).

**v9, FROZEN: A SINGLE EVALUATION ON AVA-256, FROM THE CODE `<commit>`.**

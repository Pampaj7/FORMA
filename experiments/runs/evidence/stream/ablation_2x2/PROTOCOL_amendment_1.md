> English translation of the original protocol file experiments/runs/evidence/stream/ablation_2x2/PROTOCOL_amendment_1.md; original SHA-256 df3a79432318ae52fb72224b20f66f5659ee5c548b66da396ecac3add65ea2ea. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# 2x2 ablation of the stream: amendment 1 to the protocol (written BEFORE the numbers)

Written on 11 October 2026, in the morning, by decision of the lead author after the internal review of the protocol (objections; jobs 1068219-1068222, measurements of the views in
`views_used`). It modifies `PROTOCOL.md` (sha256 e7df116b..., commit <commit>) where indicated; the rest holds as it is.
**The reference readings are those of this amendment** (`v3_work/stream/
eval_ablation_em1.py`, outputs in `em1/`); the summary with the original rules (`eval_ablation.py`, outputs in this
directory) runs anyway, for transparency, and is superseded by this one. The sha256 fingerprint of this file is in the
message of the commit that introduces it and in `PROTOCOL_amendment_1.sha256`.

**Status at the time of writing (no number of the ablation), 04:50 UTC:** trainings A-D at epochs 31-38 of 100, A' at
10, B' at 6; no embedding of the test families, no Spearman, no delta of any cell. There exist, from tests of the
script on checkpoints NOT of the ablation: `eval_check.json` and the test roots in `experiments/scratch/abl2x2_*`. The c on
`epoch010_ema` of A-D (jobs 1068232-1068235, sec. 6) is computed from the held-out data alone; its values were not read
before this commit.

## 1. FLAME: generator and resolution (internal review, point 1)

- **Fact.** In B and D the FLAME 2023 views are the native patch: 628-4,529 vertices per view (down8k about 630, remesh
  about 1,258, original and noisy 1,787, crop a little below 1,787, up60k about 4,525; `diagnostics/d1/gen.json`, set
  `flame2023`). The smallest test topology, HIFI3D down8k, has 3,310 vertices (figure from the internal review):
  five labels out of six of FLAME lie below it. B - A confounds the generator with the resolution.
- **Q1 reformulated:** "native FLAME 2023 (1,787 vertices) in place of 1/4 of the steps" (B against A, D against C, at
  equal T), not "one more generator".
- **New descriptive reading:** E_F (and E_P, I) on the `nocrop` rows with down8k on at least one side and on the other
  `nocrop` rows, with the same replicates (seed of the `nocrop` group), and their difference replicate by replicate
  (`down8k_meno_altre`). No verdict.
- **New cell B'** (`Bp`) = B with the FLAME views subdivided 1-to-4 with midpoints (linear, `igl.upsample`, as the set
  `flame2023_s1` of D1), same seeds (trainer 1234, producers 20261009) and same configuration as B:
  `STREAM_FLAME_SUBDIV=1` (opt-in, `producer.py --subdiv flame2023=1`, commit <commit>). FLAME views in B': original and
  noisy 6,986, crop about 6,600, remesh about 4,906, down8k about 2,447, up60k about 17,840 vertices: one label out of
  six below 3,310.
  - Checks (`flame_subdiv/`): with the option off, with the sources of B (flame2023 too), shards identical byte for
    byte to commit <commit> of the running cells, same recipe; run dir unchanged (`test_partial_check.json`: base, now,
    frozen copy); c3m recipe unchanged (`recipe_c3m_check.json`); with the option on: same identities, labels,
    expressions and noise seeds, non-FLAME groups identical, neutral FLAME views = procedure of D1 (identical faces,
    vertices within 8e-8), regeneration 12/12 (`check.json`). With the real producers the FLAME views are more
    expensive: 2.8 views/s with 12 processes in the test, so B' will have more reuse than B (measured, sec. 3).
  - **Job 1068239** on <host> (the node of B), trainer from 04:20 UTC, frozen copy at commit <commit>.
- **Readings with B':**
  - **R_F'** (the question "FLAME at comparable resolution"): B' - A on the 6 `nocrop` cells, per-cell threshold of the
    simple effects (delta_S, sec. 2), rules of sec. 2a;
  - B' - B, descriptive: effect of the FLAME resolution at equal generator; B' also on `all_cross`, rows with crop and
    down8k, descriptive.

## 2. Rules and noise (internal review, point 2)

**(a) Verdicts.** For R_F, R_F' and R_P1 (6 cells, benefit = E >= threshold of the cell and IC_low > 0; harm = E <=
-threshold and IC_high < 0):
- **YES**: benefit in at least 3 cells, in at least 2 families, and no cell with harm (even a single one: conservative
  rule, unchanged);
- **PARTIAL**: benefit in at least 2 cells (also the two GTs of the same family);
- **not confirmed**: benefit in a single cell;
- **NO**: no cell with benefit (sec. 5: what it means).
Harms: "confirmed harm" with at least 2 cells, "unconfirmed harm" with one. **R_P2**: "costs" with at least 2 cells
with harm, "unconfirmed cost" with one, "does not cost" with none; the cells with IC_high < 0 below threshold are
listed.

**(c) New cell A'** (`Ap`) = A with trainer seed 2345 (`STREAM_SEED`); the producer seeds stay those of A (20261009 +
1000 x node + 100000 x segment), everything else identical. A' measures the noise of initialization, order and
consumer draws with the same law of the stream, like the pair of C3F seeds of the table; it does not include the
sampling of the producers' identities (limitation). **Job 1068228** on <host> (the node of A), trainer from
03:59 UTC, frozen copy at commit <commit> (training code identical to that of A).
- **Per-cell threshold**, per (set, group, GT, distance): delta_k = max(delta_k of the protocol table,
  2.5 x m_k x |rho_A' - rho_A| / sqrt(2)), with m = 1 for a main effect (E_F, E_P), sqrt(2) for a simple effect or a
  contrast between two cells (B - A, B' - A, ...), 2 for the interaction; table of the group: `nocrop` (and down8k,
  held-out, FLAME), `all_cross`, rows with crop (and collapse). For the means over the families: the table.
- **If A' is not ready when the summary runs**, the readings come out "PROVISIONAL" (provisional) with the table
  thresholds only (`em1_provisional/`) and the summary is rerun when A' (and B') are ready (`em1/`, queued job, sec.
  8).

## 3. Reuse (internal review, point 3)

- **Correction of sec. 8 of the protocol:** reuse is NOT "equal by construction across the cells up to the speed of
  the producers". It also depends on the speed of the trainer: at equal production a faster trainer consumes more and
  reuses more (C: s/step -12% with respect to A, reuse about +20% at start-up).
- **Symmetric criterion:** |ln(va / vb)| > ln 1.2 (in place of "more than 20%") on fresh views/s, steady-state reuse
  and **unique views per epoch** (new: `d_unique_views_used` of the two ranks, mean from the second epoch on), for the
  pairs B/A, D/C, C/A, D/B, B'/A, B'/B, A'/A.
- **Direction of the bias** next to E_F, E_P and B' - A: r = mean of ln(u_treated / u_control) over the pairs of the
  effect (E_F: B/A, D/C; E_P: C/A, D/B; B' - A), u = unique views per epoch. r > 0: the treated cells see more distinct
  views, bias in favour of the effect (possible overestimate); r < 0: against (possible underestimate); flagged if
  |r| > ln 1.2. Descriptive, no correction.

## 4. Did B, D and B' learn FLAME? (internal review, point 4)

- Embeddings of the FLAME sets of D1 also for B and D (`ablation_2x2_flame_embed.sbatch`, jobs 1068246 and 1068247,
  after the evaluations 1068214 and 1068216, same checkpoint) and for A' and B' (inside their evaluations,
  `ABL_FLAME=1`).
- **Pre-rule:** if B - A on `flame2023_s1` with SR (d_P) is not positive with a CI excluding 0 (estimate > 0 and
  IC_low > 0), **R_F is "not interpretable"** (the verdict is written anyway, with the label). The same for **B' - A and
  R_F'**. D - C is reported, descriptive. Caveat: B and D saw native FLAME and `flame2023_s1` is subdivided; the native
  set `flame2023` is reported alongside, descriptive.

## 5. Preregistered wordings (internal review, point 6)

- The three test families (bilinear FaceScape, AI-NEXT "HIFI3D", FaceVerse) are East Asian 3DMMs: "at least 2
  families" is not an independent replication.
- **NO** = "no benefit >= threshold detected with one seed", not "no effect".
- A single generator (FLAME 2023) does not answer "one more generator in general".

## 6. c at 10% of the run (internal review, point 7; descriptive)

The check of `PLAN_MASSIVE.md` sec. 22.5 (lines 595-602): `calib_ckpt.sbatch` on `epoch010_ema` (6,000 steps) of A-D
(jobs 1068232-1068235, completed) and of A' and B' (jobs 1068240 and 1068241, from 05:41 UTC), in
`<cell>/eval/calib_e010`: c, c_LS, per-domain c and maximum / minimum ratio across domains, at 10% and at the end,
next to the order of magnitude of C3M (0.225-0.257). Descriptive: no rule changes.

## 7. Frozen analysis code (internal review, point 5)

- **Fixed commit: <commit>** (`eval_ablation_em1.py` in the version tested on
  checkpoints not of the ablation). sha256 of the files (also in `analysis_freeze.json`):

  - `v3_work/stream/eval_ablation.py`: `61010ced9f502ceca2917ad79f0dd4c5ad304a621788f2deebd41d5c077b07c0`
  - `v3_work/stream/eval_ablation_em1.py`: `17a20092e192b54e939b2e3952f6314bcf6767e58543b3a8de483c60ff648baf`
  - `v3_work/trainer/tools/fact_paired.py`: `cb37bf32916237077069157d8c3ac79c2838b6a85fcbebdb639b8419b2fe709a`
  - `experiments/baselines_mm/blmm_eval.py`: `7d439122deadd5c1502492c15ca463681984a2ca24fb8e2863d372c7fd12cda8`
  - `experiments/diagnostics/diag.py`: `399882d0e81b4f1e7458bb0e8bd77777cf42ad8b8847b716d667a2a11f43af4d`
  - `experiments/diagnostics/d1_stats.py`: `8d4b1985fdf2cc680a0d2cd7416ba611bb4e7b49084f3b6bfaf1c349184eb45c`
  - `v3_work/stream/slurm/ablation_2x2_summary_em1.sbatch`: `34db55b33054e09e13c9ac9cce54e4682f4d55fe280a32efc08a0428c7dbfa71`

- `ablation_2x2_summary_em1.sbatch`, outside the container, before any computation: for each file, sha256 of the
  working tree = frozen value = sha256 of the blob at the fixed commit, otherwise it exits with an error; commit, HEAD
  and git status in `code_state.json`. Inside, `eval_ablation_em1.py` rechecks the files and that every imported module
  is the expected one (path and sha256) and writes everything in `controls.json`. The lead author asked that the D3 work
  not touch `diag.py` and `d1_stats.py`.

## 8. Chain and operational risk (internal review, point 8)

| job | what | depends on |
|---|---|---|
| 1068128 / 1068130 / 1068131 / 1068129 | training A / B / C / D | - |
| 1068228 / 1068239 | training A' / B' | - |
| 1068213 / 1068214 / 1068215 / 1068216 | evaluation A / B / C / D (A100) | the training of the cell |
| 1068246 / 1068247 | FLAME only for B / D (A100) | 1068214 / 1068216 |
| 1068248 / 1068249 | evaluation A' / B' with FLAME (A100) | 1068228 / 1068239 |
| 1068250 | summary with the original rules (`eval_ablation.py`), in place of 1068217 (cancelled) | evaluations A-D, FLAME B and D |
| 1068251 | readings of the amendment, provisional (`em1_provisional/`) | evaluations A-D, FLAME B and D |
| 1068252 | readings of the amendment, final (`em1/`) | all of the above, A' and B'; after 1068251 (afterany) |

**Procedure if a training fails or goes into TIMEOUT:** the jobs in `afterok` stay hanging (DependencyNeverSatisfied).
1. The run is continued with the same line (`CELL=<cell> sbatch --nodelist=<nodo> v3_work/stream/slurm/
   ablation_2x2.sbatch`: same `STREAM_OUT`, resume from `last.pth` with the frozen copy) up to 60,000 steps.
2. The dependent jobs of that cell and those downstream (evaluation, FLAME only, summaries) are cancelled with
   `scancel` and resubmitted with the same lines and the new job id.
The first completion (D, expected around 09:05 UTC) and the start of its evaluation are checked.

## 9. Additional limitations

- A' changes only the trainer seed (sec. 2c).
- A' and B' start 1h45-2h after A-D, with three jobs per node instead of two: more contention, s/step measured.
- B' produces the FLAME views more slowly: more reuse than B (to the disadvantage of B'), measured and written down
  (sec. 3).
- The FLAME check of B uses `flame2023_s1`, subdivided, whereas B saw native FLAME (sec. 4).

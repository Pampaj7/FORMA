# End-to-end cost of the 3DMM fits and one-off costs (POST HOC)

Code `fit_e2e.py` / `fit_e2e.sbatch` (commit <commit>: all four configurations of job <job> ran with this `fit_e2e.py`, mtime 17:35:12 UTC, first configuration started at 17:35:26 UTC). Facts and sources only; no prose for the paper. "MEASURED" =
run end to end in a job; "PROJECTION" = declared extrapolation.

## 3. The pairs term of the current projection (5,290 vs 1,173 core-s)

- The term is the mean per isolated pair x 49,995,000 pairs: GNM 1.0582e-4 s, FLAME 2.3454e-5 s
  (`cost_comparison_ext/sintesi.csv`, rows `*_fit,coppia,totale_cpu,tutti`; `retrieve_ext/timing_fit/tf.py:186`,
  `timing_gnm.json:1452`).
- It times the loop of `cc_ext.py:183-192` (job <job>, <host>): `bp.composition` on ONE pair, weighted sum over the
  vertices of the **model region** on HIFI3D, GNM 7,700 vertices, FLAME 1,517
  (`posthoc/mm_agreement/fits/controls.json:23,33`), model k 1.698 / 1.610 (`calib_e2/k.json`). No rigid alignment per
  pair (the rigid alignment is per mesh, `cc_ext.py:142`). Vertex ratio 5.08, time ratio 4.5.
- Tab. 2 uses the **canonical** reading (`rv_ext.py:24,251-253`: `ma_fits.canonical`, 1,478 points, k_can 1.5688 / 1.5126,
  `mm_agreement/fits/k.json:9,19`), computed in blocks (`ma_fits.py:112`, `cgt.Canon.distances`), with a per-mesh step
  (reference space map, `to_F`, `rigid_robust`) that the projection does not time.
- Decision and the authors (29/10): measure end to end with the per-mesh canonical step and pairs in blocks (direct FR
  and canonical composite); the isolated per-pair loop only as a check.

## 1. Fits on the 10,000 synthetic meshes of FORMA: end-to-end measurement

### Protocol (declared choices)

- **Meshes.** The same as in the FORMA measurement (job <job>): no list file in `cost_comparison_ext/e2e_synth/`.
  The set is defined by `experiments/point_variants/dgcnn/e2e.py:64-90` (`stage`, `N_PER` = 5,000): the first 5,000 `_GTready_`
  meshes of `datasets/GNM_DISTILL/shards` and of `datasets/ICT_SCALE/shards`, shards in order. `fit_e2e.sbatch` calls the
  same function (`e2e.py stage`, not timed, as for FORMA).
- **Node.** <host> (Xeon Platinum 8168), 16 physical cores (`--hint=nomultithread`), one process pinned per core
  (`e2e.physical_cpus` / `e2e._pin`), OMP/MKL/OPENBLAS = 1. Without `--exclusive` (node full of other users' jobs with a
  6-day limit): load recorded before each configuration (`state` in the log, as in `e2e.sbatch`).
- **Configurations**, one after the other in the same allocation: a. GNM vB, b. FLAME 2023 vB, c. GNM standard,
  d. FLAME 2023 standard.
- **Fits on the synthetic meshes** (POST HOC, like the held-out ones of `bp_e2.run_heldout`, `bp_e2.py:197-244`): in-memory view per
  domain (E12 frame, L from `trainer_v3/factorized/calib_heldout_bl/params.json`), model region per domain saved
  by `bp_e2.py heldout` (`calib_e2/<modello>.npz`, `region_gnm`, `region_ict`: GNM 8,167 / 8,906 vertices, FLAME 1,549 /
  1,736), expression not free (as for the held-out ones and Tab. 2 on HIFI3D). vB: `bp.fit_registered` + `bp.fit_loop` with the
  frozen `bp.LOOP`; standard: `bp.fit_points` (jaw for FLAME only, `bp.py:304-307`), failures as in `bp_fit._one`.
- **Inside the measured time**: imports, contexts, `mf.full_model` and `cn.sp.linear` (one-off, `avvio`); per mesh
  loading + fixed frame rotation (`blmm.work_coords`), similarity ICP + NICP (`bp.enroll_model`),
  coefficients, vB, map onto the 1,478 points + `to_F` + `rigid_robust` + S; all 49,995,000 pairs in blocks in direct
  FR and canonical composite. Outside: staging, checks.
- **`rigid_robust` per mesh.** It is independent per mesh (`cgt.py:113-136`: Umeyama, weighted median and Tukey weights per
  row; in a block, meshes that have already converged only do extra iterations below the tolerances 1e-9 / 1e-7). Check
  run: FR and composite per mesh vs `ma_fits.canonical` in a block on the same betas, maximum deviation <= 5.30e-7 mm
  in the trial (below).

### Trial on 160 meshes (job <job>, <host>, AMD EPYC 7302: NOT the reference node)

| config. | meshes | failed | wall s | startup s | meshes s | pairs s | per mesh, mean s | projection 10^4, min |
|---|---|---|---|---|---|---|---|---|
| GNM vB | 160 | 0 | 167.5 | 14.7 | 152.8 | 0.04 | 5.84 | 62.6 |
| FLAME vB | 160 | 0 | 53.1 | 5.1 | 47.9 | 0.04 | 2.32 | 25.7 |
| GNM std | 160 | 0 | 81.8 | 7.6 | 74.2 | 0.04 | 4.81 | 51.7 |
| FLAME std | 160 | 0 | 253.6 | 3.8 | 249.8 | 0.04 | 21.27 | 223.1 |

Checks of the trial: FR / composite vs `ma_fits.canonical` max 5.30e-7 mm; isolated per-pair loop vs the blocks
<= 4.92e-11. Used to size `--time` (10 h for the 4 configurations; job <job> took 3 h 28 min).

### Full measurement (job <job>, <host>, 29/10 17:35-21:02 UTC, MEASURED)

Sources: `synth/synth_<modello>_<variant>.json`, log `forma-fit-e2e-<job>.out` (not in git). Xeon Platinum 8168,
physical cores 16-31 (`cpu_fissate`), 10,000 meshes (5,000 GNM + 5,000 ICT), 49,995,000 pairs, 0 failed or non-finite fits
in all four configurations. Node shared with other users' jobs. Load of the other users = 1-min load minus our 16 processes: about
19-24 at the start of the configurations (`state` in the log: load 34.8-40.2) and 23-30 at the end of the measurement
(`loadavg_fine_misura` in the json files: 38.8-45.9), on 96 logical CPUs. For comparison, FORMA (job <job>, one process): load
19.3 at the start of the dn step and 28.2 at the end (`experiments/logs/dg-e2e-<job>.out:21,34`). Any effect of the load
penalizes the fits, not FORMA. MaxRSS 7.8 GB.

| config. | wall | startup s | meshes, wall s | pairs s (blocks, FR + composite) | core-h (meshes + startup + pairs) | per mesh median / mean s |
|---|---|---|---|---|---|---|
| a. GNM vB | 2,098.1 s = 35.0 min | 18.1 | 2,052.6 | 26.5 | 8.81 | 3.103 / 3.167 |
| b. FLAME 2023 vB | 829.0 s = 13.8 min | 3.8 | 797.8 | 26.5 | 3.51 | 1.257 / 1.260 |
| c. GNM standard | 1,732.0 s = 28.9 min | 4.5 | 1,700.0 | 26.5 | 7.51 | 2.706 / 2.702 |
| d. FLAME 2023 standard | 7,521.4 s = 2.09 h | 10.3 | 7,483.3 | 26.9 | 33.0 | 12.424 / 11.877 |

Per-mesh phases, median / mean (s):

| config. | loading | registration (sim. ICP + NICP) | coefficients | vB | map and alignment |
|---|---|---|---|---|---|
| a. GNM vB | 0.0063 / 0.0066 | 2.117 / 2.185 | 0.244 / 0.222 | 0.742 / 0.742 | 0.0088 / 0.0104 |
| b. FLAME vB | 0.0062 / 0.0065 | 0.639 / 0.650 | 0.205 / 0.195 | 0.392 / 0.397 | 0.0100 / 0.0118 |
| c. GNM std | 0.0036 / 0.0038 | 2.148 / 2.215 | 0.565 / 0.472 | - | 0.0081 / 0.0104 |
| d. FLAME std | 0.0041 / 0.0044 | 0.649 / 0.660 | 11.630 / 11.200 | - | 0.0099 / 0.0130 |

- FLAME standard: the coefficients (`bp.fit_points` with the scalar jaw search at every iteration,
  `bp.py:304-307`) cost 11.2 s per mesh on average, 57 times variant A of vB (0.195 s) (which fixes the jaw on the synthetic meshes).
- Checks: FR and composite per mesh vs `ma_fits.canonical` in a block on the first 1,000 meshes, max 2.2e-7 - 5.9e-7 mm
  (the four configs.): per-mesh `rigid_robust` is equivalent to the block one. Isolated per-pair loop on 10^5 pairs
  (the two readings together, as in `cc_ext.fit`): 7.7e-5 - 8.1e-5 s per pair, projection to all pairs 3,833-4,074
  core-s; deviation from the blocks <= 2.6e-11. The same pairs in blocks: 26.5 s for both readings.

### Deviation from the current projection and its decomposition (vB)

The end-to-end measurement replaces a projection made on another region (the model one, HIFI3D), with another k (the
model one), without the per-mesh canonical step and with isolated pairs (point 3). Current projection = (10^4 x mean per mesh
HIFI3D + pairs term) / 16 (`scala_ext.csv`, `timing_<m>.json:proiezione_N1e4`).

| item (wall s) | GNM vB | FLAME vB |
|---|---|---|
| current projection | 2,231.1 (37.2 min) | 777.0 (12.9 min) |
| per mesh: measured / 16 vs projected / 16 (3.167 vs 3.041 s; 1.260 vs 1.126 s) | +78.9 | +83.7 |
| processes: meshes wall - core-s / 16 (cold import in the 16 processes, tail of the last mesh) | +73.3 | +10.4 |
| pairs: measured canonical blocks vs pairs term / 16 | -304.2 (26.5 vs 330.7) | -46.8 (26.5 vs 73.3) |
| startup (imports, contexts, reference space map) | +18.1 | +3.8 |
| other (collection of the results between pool and pairs) | +0.9 | +0.9 |
| **measured** | **2,098.1 (35.0 min), -6.0%** | **829.0 (13.8 min), +6.7%** |

- The per-mesh difference mixes together different mesh sets and regions (synthetic GNM/ICT, regions of 8,167/8,906 vertices for
  GNM and 1,549/1,736 for FLAME, vs HIFI3D 7,700 / 1,517), the canonical step (0.010-0.012 s per mesh, inside) and the
  node load; the three parts cannot be separated with these data.
- The first block (GNM vB) pays the cold import of the libraries from shared storage in the 16 processes (+73 s; from the second
  configuration on 10-60 s): inside the measured time, like the startup of FORMA.
- FORMA measured end to end on the same meshes and on the same node: 41.6 min (DN, GPU operators) and 1.25 min (DGCNN).
  Ratios fit / FORMA-DN measured: GNM vB 0.84, FLAME vB 0.33, GNM std 0.69, FLAME std 3.01. Different protocols:
  FORMA-DN is measured with 1 process and the CPU phases in series, the fits with 16 processes. Against the ESTIMATED ceiling of FORMA
  with the CPU phases parallelized (about 28.5 min, point 2, not measured): 1.23 / 0.48 / 1.01 / 4.40 (ESTIMATE).

### .tex rows

In `rows.tex` (this folder), in the format of the current tables. Tab. 2: only the "neutral" parts of the fit
rows change; the "expressive" parts (57.8 min, 4.5 h) remain PROJECTIONS (point 4, measurement not launched). supp:tab:cost: only
the rows at N = 10,000 are measured; the rows at 100 and 1,000 remain projections of `scala_ext`. The x FORMA factor of the
fit rows has the numerator MEASURED on the synthetic meshes and the denominator PROJECTED (row "FORMA (operators on
GPU)" of `scala_ext`, from the times on HIFI3D). The current caption of
supp:tab:cost says "projected ... (not end-to-end runs)": for the fit rows this no longer holds (prose for the authors).

## 4. Expressive scans (58 min GNM, 4.5 h FLAME in Tab. 2)

- **They are PROJECTIONS**, not measurements: `rv_ext.costs` (`rv_ext.py:422-428`) reads
  `retrieve_ext/timing_fit/timing_<m>.json` -> `proiezione_N1e4.famos_mean.wall_s_16core`.
- **How**: `tf.py` (job <job>, <host>, 28/10 15:54-16:02 UTC) times `rv_ext._fit` (vB, free expression, famos
  region: GNM 8,631, FLAME 1,697 vertices) on 20 of the 150 FaMoS TEST scans (equally spaced indices), 1 warm-up
  round (pool of 4) + 3 serial rounds, GNM and FLAME in parallel in the same job. Formula: (10^4 x mean per
  scan + HIFI3D pairs term of `scala_ext`) / 16.
  - GNM: 10^4 x 5.017 s + 5,290.5 = 55,463 core-s -> 3,466 s = 57.8 min.
  - FLAME: 10^4 x 25.579 s + 1,172.6 = 256,960 core-s -> 16,060 s = 4.46 h.
  - Per phase (mean s): GNM NICP 2.14, A 0.70, B 2.17; FLAME NICP 0.61, A 15.39, B 9.49 (regression A with free jaw
    and expression dominates).
  - Same problem as point 3: the pairs term is the one of the model region on HIFI3D, isolated pairs; no
    canonical step.
  - The `seconds` of the `fits` step of rv_ext (32 processes, shared node) give medians 9.48 / 69.6 s, vs 4.88 / 26.4 s
    of tf.py: this is why the projection uses tf.py.
- **Measurement prepared, NOT launched**: `FE_SET=famos FE_CONFIGS="gnm:vb flame2023:vb" sbatch
  experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.sbatch` (150 scans, same protocol as point 1, projection to 10^4
  declared with the pairs measured in blocks on 10^4 repeated rows).
  - Shakedown (job <job>, <host>, 16 scans, GNM only, outputs deleted): betas vs `fits/gnm.npz` of rv_ext
    2.7e-12; FR / composite vs `ma_fits.canonical` 2.4e-8; 4.93 s per scan.
  - **Cost estimate**: GNM 150 x ~5 s / 16 ~ 1 min, FLAME 150 x ~26 s / 16 ~ 4 min, plus startup, import in the processes
    (~1 min cold) and checks: ~10 min of a 16-core allocation (~3 core-h), `--time=00:30:00`.
  - **Expected** (ESTIMATE from the per-scan times of tf.py, not measured): GNM ~52 min (-10% from 57.8, because the
    pairs term of 5,290 core-s disappears), FLAME ~4.4 h (-0.5%).

## 5. One-off costs outside every time of Tab. 2 (facts only)

| item | what | order of magnitude | source |
|---|---|---|---|
| Fit: region | `bp.region`: model mean brought onto each reference with 2 rigid open3d ICPs and per-vertex vote (synthetic: 1 mean mesh; FaMoS: 15 gallery scans; held-out: 100 original per domain) | not recorded | `bp.py:188-211`; `baselines_param/<view>/<modello>/region.json` (without times) |
| Fit: k of the model region | `bp_e2.py heldout`: vB fit of the 1,500 held-out meshes + d_P on the 297,000 pairs | GNM 328.7 s, FLAME 111.0 s wall (32 processes, default of `bp.sbatch`) | `calib_e2/{gnm,flame2023}.json` `wall_s` |
| Fit: canonical k | `ma_fits.k_canonical`: canonical map of the saved held-out betas, no new fit | not recorded separately | `ma_fits.py:129-160` |
| Fit: template -> region map | barycentric maps `vidx_<dom>`, `bary_<dom>` of `datasets/UNIFIED_GT/unified_space.npz` (`Space.linear`) and GT-F frame | not recorded | `v3_work/unified_gt/shapes.py:53-58`; `cgt.py:88-94` |
| FORMA-Compact: training | 1 A100 per seed | 4.93 / 4.91 h (job 5:06:34 / 5:05:10), ~4.9 GPU-h per seed | the training recipe of the paper (App. "Training recipe"); `paper/main_paper.tex:537` |
| FORMA-Full: training | 3 A100 (steps 1-110,972) then 3 A10 | 1:37:53 + 19:16:08 + 62:00:10 = 82.9 h, ~249 GPU-h | same |
| FORMA-Open: training | 3 A10 | 60:33:57, ~182 GPU-h | same |
| FORMA: calibration of c | Full / Open: embeddings of the held-out set of the massive run and median; Compact: `factorized_calibration.csv` | Full 212.2 s, Open 108.7 s on one A10; Compact not recorded | `massive_eval/calib/{main,open}.json` `seconds`; `trainer_v3/factorized_calibration.csv` |

## 2. FORMA under the same conditions (optional): NOT done

CANCELLED by the authors on 30/10: the serial measurement of FORMA (job <job>) remains the reference one. The wrapper written
for the trial was never run (job <job> cancelled before start) and was discarded.

- The FORMA-DN measurement is a serial loop in `e2e.py:209-312` (frozen): per mesh `gpu_ops.prepare` (CPU),
  operators on GPU, writing and re-reading of the operators npz (`GTReadyDataset`), transfer, forward.
- Parallelizing the CPU phases without touching `e2e.py` means rewriting that loop in a new wrapper as a
  producer-consumer pipeline: CPU pool for `prepare` and for writing/re-reading, main process with CUDA for operators and
  forward, pool started before CUDA initialization. About 150-200 lines, one trial and one measurement on <host> with
  the V100. Not trivial: not done.
- Ceiling of the gain (ESTIMATE from the phases of `e2e_synth/dn.json`): the CPU phases add up to ~817 s of 2,497 (loading 53.5,
  prep 58.7, writing 151.5, re-reading 552.9); with ideal parallelism on 16 cores what would remain is GPU (1,516 s) +
  forward (114 s) + transfer (28 s) + ~51 s, i.e. ~28.5 min vs 41.6.

## 6. Resources of the rows measured end to end (N = 10,000; no new measurement)

Sources: `cost_comparison_ext/e2e_synth/dn.json:5-16` and `dgcnn.json:5-14` (job <job>: one process, one V100, phases in
series, allocation of 16 physical cores); `synth/synth_<modello>_<variant>.json` (job <job>: 16 processes, V100
allocated and not used).

- **GPU (h)** = time of the phases synchronized with the device, the same semantics as the GPU (h) column of supp:tab:cost.
  For DN these are MIXED phases: `operatori_gpu` contains the m x m `eigh` on CPU (`gpu_eig.py:314-322`, 35.4 ms per mesh in
  job <job> on <host>, `cost_comparison_ext/results.md:279`), the symbolic analysis and reordering of cuDSS on the host with 8
  threads (`gpu_eig.py:55,66-70`, `host_threads=8`) and the device -> host copy (`gpu_ops.py:719`). The real occupancy
  of the GPU is NOT measured. Only in the text, the ALLOCATED GPU (wall x 1 V100): DN 0.694 h, DGCNN 0.0208 h, fits
  0.583 / 0.230 / 0.481 / 2.089 h (V100 allocated and idle).
- **CPU core-h of FORMA**: the CPU time of the process is NOT recorded, and the process is not single-threaded (cuDSS uses 8
  host threads). Estimate bounded by the sacct `TotalCPU` of job <job> (4,642 s, read with sacct on 29/10): removing the
  ICP pairs (2,025.3 core-s, sum of `coppie_core_s` in `e2e_synth/icp_{synth,hifi3d}.json`) and DGCNN (29-75 s),
  2,542-2,588 core-s remain for DN, staging, imports, loading of the ICP meshes and report, which cannot be separated.
  DN is therefore about 1 core x wall: about 0.65-0.70 core-h (estimate, not measurement). DGCNN: between the CPU-only phases (0.0081)
  and 1 core x wall (0.0208), not separable.
- **CPU core-h of the fits** = sum of the per-mesh times of the 16 pinned single-thread processes (`core_s_mesh`, line 47) + startup
  + pairs. Check: `TotalCPU` of job <job> = 190,886 s, vs 190,201 s summed from the json files (+0.36%: staging
  and imports).

| row | wall | CPU core-h | GPU (h), GPU phases | idle resources |
|---|---|---|---|---|
| FORMA-DN, 1 process | 2,497.3 s = 41.6 min | ~0.65-0.70 (estimate) | 0.460 (mixed phases) | 15 cores of 16 for the whole time: 10.41 core-h |
| FORMA-DGCNN, 1 process | 75.0 s = 1.25 min | 0.0081-0.0208 | 0.0110 | 15 cores of 16: 0.31 core-h |
| GNM vB | 2,098.1 s = 35.0 min | 8.81 | 0 | the V100 for the whole time; 15 cores during startup and pairs (44.6 s) |
| FLAME 2023 vB | 829.0 s = 13.8 min | 3.51 | 0 | the V100; 15 cores during startup and pairs (30.3 s) |
| GNM standard | 1,732.0 s = 28.9 min | 7.51 | 0 | the V100; 15 cores during startup and pairs (31.0 s) |
| FLAME 2023 standard | 7,521.4 s = 2.09 h | 33.0 | 0 | the V100; 15 cores during startup and pairs (37.2 s) |

- Phases with the GPU: DN `operatori_gpu` + `trasferimento` + `forward` = 1,657.2 s; DGCNN `trasferimento` + `centratura`
  + `campionamento` + `forward` = 39.4 s.
- CPU-only phases of DN: `caricamento_area` 53.5 + `tabella_scala` 0.01 + `operatori_cpu_prep` 58.7 +
  `scrittura_operatori` 151.5 + `lettura_operatori` 552.9 = 816.7 s. Writing and re-reading the operators npz
  are the path of the service loader. DGCNN: `caricamento` 26.0 + `cornice` 3.1 = 29.1 s.
- .tex rows in `rows.tex`, section "measured resources". The "x FORMA" is against FORMA-DN measured (1.00).

## 7. Throughput per resource and projection to k GPUs / k cores (PROJECTION from measured components)

Per-mesh times = sums of the phases / 10,000 (means), from the same sources as point 6. NOT measured: scaling on more
GPUs or on more than 16 cores, FORMA with the CPU phases in parallel, the real occupancy of the GPU, GPUs other than the V100, the
CPU share of cuDSS inside `operatori_gpu`. The projections are linear and assume ideal parallelism (no contention for
memory, I/O or PCIe).

| method | phases with the GPU, ms/mesh | CPU-only phases, ms/mesh | throughput |
|---|---|---|---|
| FORMA-DN | 165.7 (operators 151.6, mixed CPU+GPU phase with the eigh on CPU ~35.4; transfer 2.8; forward 11.4) | 81.7 (operators reading 55.3) | 21,724 meshes / GPU-h (phases with the GPU) |
| FORMA-DGCNN | 3.94 (forward 2.56; sampling 0.66; centering 0.47; transfer 0.25) | 2.91 (loading 2.60) | 912,670 meshes / GPU-h (phases with the GPU) |
| GNM vB | - | 3,166.9 (registration 2,185 = 69%) | 1,136.8 meshes / core-h |
| FLAME 2023 vB | - | 1,259.9 (registration 650 = 52%) | 2,857.5 meshes / core-h |
| GNM standard | - | 2,702.0 (registration 2,215 = 82%) | 1,332.3 meshes / core-h |
| FLAME 2023 standard | - | 11,876.9 (coefficients 11,200 = 94%) | 303.1 meshes / core-h |

- **Case most favourable to FORMA** (only the phases with the GPU of DN vs the per-mesh core-s of the fits): meshes / GPU-h over
  meshes / core-h = 19.1 (GNM vB), 7.6 (FLAME vB), 16.3 (GNM std), 71.7 (FLAME std).
- **With the resources as measured** (DN: 10^4 meshes in 0.694 allocated GPU-h = 14,416 meshes / GPU-h; fits: 10^4 meshes in the
  measured core-h 8.81 / 3.51 / 7.51 / 33.0 = 1,135 / 2,851 / 1,331 / 303 meshes / core-h): 12.7 (GNM vB), 5.1 (FLAME
  vB), 10.8 (GNM std), 47.6 (FLAME std).
- Both compare different resource units (one GPU-hour vs one core-hour).

**10^4 meshes with k GPUs (FORMA, phases with the GPU / k; in addition startup ~5.7 s and pairs ~0.6 s on GPU):**

| k | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| FORMA-DN, phases with the GPU / k | 27.6 min | 13.8 min | 6.9 min | 3.5 min | 1.7 min |
| FORMA-DGCNN, phases with the GPU / k | 39.4 s | 19.7 s | 9.9 s | 4.9 s | 2.5 s |

- DN: the longest phase is the computation of the operators (`operatori_gpu`, 1,515.9 s of 1,657.2), mixed phase: decomposition
  of the Laplacian on GPU, m x m `eigh` on CPU (~354 s on 10^4 meshes at the value of job <job>) and cuDSS analysis on the host.
- With a single CPU process, as in the measurement, the CPU part does not scale with k:
  - DN: with the `eigh` counted as CPU, CPU ~117.1 ms per mesh (81.7 + 35.4) and GPU ~130.3 ms (165.7 - 35.4). The CPU
    (1,171 s) exceeds GPU / k already from k = 2 (651 s); about 0.9 k CPU cores in parallel are needed to avoid being the bottleneck
    (117.1 / 130.3), not measured. The CPU share of cuDSS, not separated, would raise the CPU part further.
  - DGCNN: 29.1 s exceeds the GPU part / k from k = 2 (19.7 s). The limit becomes mesh loading (26.0 s); about
    0.74 k cores are needed (29.1 / 39.4), not measured.

**10^4 meshes with k cores (fits, only the per-mesh part = `core_s_mesh` / k; in addition startup 4-18 s and pairs in blocks
26.5 s on one core):**

| k | 16 (measured: meshes wall) | 32 | 64 | 128 |
|---|---|---|---|---|
| GNM vB | 33.0 min (34.2 min) | 16.5 min | 8.2 min | 4.1 min |
| FLAME 2023 vB | 13.1 min (13.3 min) | 6.6 min | 3.3 min | 1.6 min |
| GNM standard | 28.1 min (28.3 min) | 14.1 min | 7.0 min | 3.5 min |
| FLAME 2023 standard | 2.06 h (2.08 h) | 1.03 h | 30.9 min | 15.5 min |

- Per-mesh bottleneck: similarity ICP registration + NICP (GNM vB and std, FLAME vB); coefficients with the
  jaw search (FLAME std). At large k, the fixed part on one core (pairs 26.5 s, startup) and the import in the
  processes (73 s cold in the measurement) weigh in.
- Cores to match one GPU of FORMA-DN, case most favourable to FORMA (phases with the GPU, 1,657.2 s): 19.1 (GNM vB),
  7.6 (FLAME vB), 16.3 (GNM std), 71.7 (FLAME std); with the resources as measured: 12.7 / 5.1 / 10.8 / 47.6.

## 8. FORMA on CPU only and fits on GPU (POST HOC, 30/10)

Code `forma_cpu.py` / `forma_cpu.sbatch` (FORMA on CPU), `fit_profile.py` / `fit_profile.sbatch` (profile of the fits),
`fit_e2e.sbatch` unchanged (fits on 800 meshes). Outputs in `cpu/`; logs `forma-*-<job>.out` (not in git).

### Node: NOT the requested one

- <host>/03 (Xeon 8168) full on 30/10: 96/96 CPUs taken by `<qos>` jobs of another user (ending 4-5/11), not
  preemptible by `<qos>`; the `normal` QoS was blocked by `QOSMaxJobsPerUserLimit` (12 jobs: the loss
  ablation). Measurement on AMD EPYC 7302 (<host>, 2 sockets, 16 physical cores `--hint=nomultithread`, `--gres=NONE`,
  `<qos> --requeue`), and the four fits RE-MEASURED on the same node as the dn step (800 meshes) for the ratios.
- The same fit costs ~1.8 times more on the EPYC than on the Xeon (per mesh: GNM vB 5.745 vs 3.167 s, FLAME vB 2.287
  vs 1.260, GNM std 4.726 vs 2.702, FLAME std 21.745 vs 11.877): the CPU times of FORMA below are NOT
  those of the Xeon and are not projected onto the Xeon (the ratio between nodes depends on the workload).
- Without GPU, verified: `cuda_disponibile` false and `CUDA_VISIBLE_DEVICES` empty (`cpu/cpu_{dn,dgcnn}.json:6-7`), sacct
  `AllocTRES` = cpu=32,mem=32G (no gres) for <job> and <job>; `forma_cpu.py` stops if torch sees a GPU.

### Measurements (MEASURED, 10,000 meshes of `e2e.stage`, 16 single-thread processes pinned to 16 physical cores)

- **FORMA-DGCNN CPU** (job <job>, <host>; preempted during dn AFTER writing `cpu/cpu_dgcnn.json`, then
  cancelled by hand; <job> is a NEW job that skipped dgcnn because the json already existed; exact commands in
  an internal note (not included)): wall 539.0 s = 8.98 min (`cpu_dgcnn.json:52`); startup 11.5, meshes 513.1, pairs 14.1 s
  (`:53-55`); per mesh 0.819 core-s on average (forward 0.803); 2.28 core-h (`:58`).
- **FORMA-DN CPU** (job <job>, <host>, 15:10-16:27 UTC, seff: 20:02:17 CPU over 1:16:35, 49% of 32 logical CPUs = 16
  full cores): wall 4,553.5 s = 75.9 min (`cpu_dn.json:52`); step 1 (area) 15.7, startup 10.8, meshes 4,510.1, pairs 16.6 s
  (`:53-57`); per mesh 7.199 core-s on average, median 6.651, of which operators `compute_operators` 6.134 (85%), forward
  0.893, npz reading 0.117, writing 0.033; 20.0 core-h (`:60`).
- **Fits on the same node as dn** (job <job>, <host>, 800 meshes = first 400 GNM + 400 ICT, 0 failed; PROJECTION to
  10^4 = startup + 10^4 x mean / 16 + pairs measured in blocks on 10^4 rows; `cpu/fit_a40/synth_<m>_<v>.json:94,100-103`):

| method (EPYC 7302, 16 cores) | per mesh, core-s (mean) | 10^4 meshes wall | pairs 10^4, 1 thread (s) | source |
|---|---|---|---|---|
| FORMA-DN, CPU operators | 7.199 | 75.9 min (MEASURED) | 16.6 | `cpu/cpu_dn.json` |
| FORMA-DGCNN | 0.819 | 8.98 min (MEASURED) | 14.1 | `cpu/cpu_dgcnn.json` |
| GNM vB | 5.745 | 61.6 min (PROJECTION from 800) | 86.6 | `cpu/fit_a40/synth_gnm_vb.json` |
| FLAME 2023 vB | 2.287 | 25.3 min (same) | 86.7 | `cpu/fit_a40/synth_flame2023_vb.json` |
| GNM std | 4.726 | 50.8 min (same) | 86.7 | `cpu/fit_a40/synth_gnm_std.json` |
| FLAME 2023 std | 21.745 | 3.80 h (same) | 86.4 | `cpu/fit_a40/synth_flame2023_std.json` |

- Same node (<host>), fit (PROJ. from 800) / FORMA-DN CPU (MEAS.), wall at 10^4: 0.81 (GNM vB), 0.33 (FLAME vB),
  0.67 (GNM std), 3.00 (FLAME std).
- DIFFERENT node of the same type (DGCNN on <host>, fits on <host>), fit / FORMA-DGCNN CPU: 6.9 / 2.8 / 5.7 / 25.4.
- Under full load (16 processes) the per-mesh core-s are higher than with a single process: FLAME std 21.7 s in the 16
  processes (<job>) vs 17.3 s with the single-process profile (277.1 s / 16 meshes, `cpu/fit_profile.json`, <host>,
  cProfile included); the core-s of the 16 processes is the quantity of the table.
- O(N^2) pairs: FORMA = `e2e.all_pairs` (calibrated d_F and d_P from the vectors [log s, u], torch cdist in blocks) single-
  threaded; fits = `cgt.Canon.distances` (FR and composite, Gram matrix on 1,478 x 3 = 4,434 weighted coordinates, numpy,
  `cgt.py:173-178,194-198`) single-threaded. On the Xeon the fits: 26.5 s (`synth/synth_gnm_vb.json:45`).
- Load: load 4.6 at the start of dn and 13.3 at the end (`cpu_dn.json` `loadavg_*`, 64 logical CPUs, 16 of our processes):
  node less loaded than <host> in the fit measurement (load 35-46 on 96).

Checks (outside the timing):
- DN: CPU vs GPU embeddings (bk32 operators, job <job>) on the 10,000 meshes: max |dZ| 1.28e-5, median 3.6e-7;
  d_P (norm on u) on 19,998 pairs: max rel 2.7e-5 (`cpu_dn.json:144-`). Below `cc.TOL_Z_GPU` = 1e-3.
- DGCNN: max |dZ| CPU vs GPU 0.083 (median 0.0075; d_P max rel 0.49) (`cpu_dgcnn.json:126-`). It is NOT a numerical
  error: the sampling of the 2,048 points uses `torch.Generator(device)` with seed 0 (`point_v3.py:298`), so CPU and
  CUDA sample different points. Already seen in `cost_comparison_ext/dgcnn_pure/checks.json:18-24` (0.051).
  - The two-seed check inside `cpu_dgcnn.json:138-` (first 1,000 meshes: max 0.056 between seeds vs 0.066 CPU-GPU)
    covers ONLY GNM (the GNM shards come first, `e2e.py:46,69-80`): superseded by the stratified check below.
  - Stratified (job <job>, <host>, first 500 GNM + 500 ICT, `cpu/seeds_dgcnn.json:46-89`), |dZ| median / max:

| domain | CPU seed 1 vs CPU seed 0 | CPU (seed 0) vs GPU | d_P max rel: seeds / CPU-GPU |
|---|---|---|---|
| GNM | 0.0072 / 0.0513 | 0.0067 / 0.0516 | 0.42 / 0.62 |
| ICT | 0.0083 / 0.0603 | 0.0083 / 0.0674 | 0.47 / 0.51 |

  - In both domains the CPU-GPU median is equal to or below the one between two CPU seeds (0.0067 vs 0.0072; 0.0083 and
    0.0083) and the maximum is 1.0-1.1 times the one
    between seeds: the CPU-GPU deviation is compatible with sampling noise. The maximum 0.083 on the 10,000 meshes is a
    maximum over 10 times more meshes and is not directly comparable with these (noise between seeds on 10^4 not measured).
- Pairs: `e2e.pairs_check` vs `fact_paired.distances`, max rel 5.9e-8 (DN and DGCNN).
- Fits on 800: FR / composite vs `ma_fits.canonical` <= 5.3e-7 mm, 0 failed.

### Fits on GPU: the code does NOT support it (read in the code + measured profile)

The whole fit is numpy / scipy / open3d on CPU; no torch, device or pytorch3d in the fit path (torch in `bp.py`
only in `varifold_measure`, `bp.py:583-600`, outside the fit). Per phase:
- Similarity ICP: open3d legacy `registration_icp`, CPU only (`experiments/indomain/ir_simicp.py:40-53`); open3d 0.18.0 of the
  venv without CUDA (`cpu/fit_profile.json:4-5`).
- NICP: `faceBench/facebench/nonrigid_aligners/nonrigid_icp.py` (frozen): 2D Delaunay and adjacency in Python (`:53,
  97-109`), neighbours with scipy KDTree (`:91-94`), sparse normal system with SuperLU `splu` and `spsolve` (`:124-135`).
- Coefficients: dense numpy + `scipy.optimize.minimize_scalar` for the FLAME jaw (`bp.py:294-323`, `bp.py:432-483`).
- vB: closest point with open3d `RaycastingScene` on CPU (`bp.py:495-510`), then `fit_corr` (`bp.py:556-580`).
- Per-mesh canonical reading and pairs: numpy (`fit_e2e.py:101-106`, `cgt.py:173-198`).

Profile (job <job>, <host>, EPYC 7302, 16 meshes per config., one thread, cProfile: the shares are what counts;
`cpu/fit_profile.json`), share of the per-mesh time:

| config. | registration | of which NICP, sparse system | of which triangular `spsolve` | coefficients | vB | other |
|---|---|---|---|---|---|---|
| GNM vB | 69% | 64% | 46% | 6% | 24% | 1% |
| FLAME vB | 54% | 48% | 35% | 11% | 33% | 2% |
| GNM std | 87% | 81% | 59% | 13% | - | 1% |
| FLAME std | 7% | 6% | 4% | 93% (jaw search 83%: 22.5 searches and 202 evaluations of `jaw_system` + `solve_coef` per mesh) | - | <1% |

- NICP: 2 iterations per mesh (32 calls of `_spsolve_system` on 16 meshes), system of 4 x 4,096 = 16,384 unknowns for
  GNM, 4 x 1,549-1,736 for FLAME (`vertici_template_nicp`). Each iteration calls `splu` 3 times: on A^T A and inside
  each `spsolve(LU.L / LU.U, sparse b)` (`nonrigid_icp.py:126,132-133`), which refactorizes the triangular factors.

**Estimate of porting to GPU (ESTIMATE, no measurement):**
- Work: NICP in torch with cuDSS (already in the repo, `.venv_e10`, `gpu_eig.py`) and KNN on GPU 8-16 h; similarity ICP
  in torch (Umeyama + KNN, open3d stopping criteria) 4-8 h; `fit_points` / `fit_corr` / `jaw_system` in torch 6-12 h;
  closest point on mesh on GPU 4-8 h (or it stays on CPU); check that betas and distances of Tab. 2 do not change (the
  protocol is frozen) 8-16 h plus the jobs. Total ~30-60 h.
- Per-mesh gain, one mesh at a time on a V100: NICP (2 sparse factorizations of 16k unknowns + KNN 4,096 x
  4,096) from ~2.1 s (Xeon) to ~0.03-0.1 s; dense coefficients and vB 5-30x; jaw search of FLAME std (~200
  systems 5k x 400 per mesh) from ~9.9 s (83% of 11.877 s, Xeon) to ~0.1-0.3 s. Per mesh: GNM vB ~0.15-0.35 s, FLAME vB
  ~0.1-0.25, GNM std ~0.1-0.25, FLAME std ~0.2-0.5 s of GPU.
- The vB estimates hold ONLY if the closest point (`RaycastingScene`) also moves to GPU; if it stays on CPU, the vB
  phase (24% GNM vB, 33% FLAME vB of the per-mesh time) stays on CPU and the estimate does not hold.
- At 10^4 meshes on one V100, vs the 16 measured Xeon cores: GNM vB ~25-60 min vs 35.0 (from 1.4 times better to 1.7
  times worse); FLAME vB ~15-40 min vs 13.8: WORSE than the CPU; GNM std ~15-40 min vs 28.9 (between 1.9 times
  better and 1.4 worse); FLAME std ~30-80 min vs 2.09 h: gain of a factor 1.6-4. Beyond that, batching of several
  meshes is needed (small systems, GPU poorly occupied), not estimated.
- Without GPU (ESTIMATE from the profile): replacing the two triangular `spsolve` with `LU.solve` would remove about 46% (GNM vB),
  35% (FLAME vB), 59% (GNM std), 4% (FLAME std) of the per-mesh time. Not done: `nonrigid_icp.py` is frozen.
- Pairs of the fits on GPU (ESTIMATE): two Gram matrices 10^4 x 10^4 x 4,434 in fp64 = 1.8e12 flop, ~0.3 s on V100 plus the
  copy of 2 x 800 MB to the host: < 1 s, like FORMA (0.65 / 0.59 s measured, `e2e_synth/{dn,dgcnn}.json:7`).

### Summary table (N = 10,000; per mesh = mean; units in every cell)

| method | per mesh CPU, 16 processes (core-s/mesh) | 10^4 wall, 16 CPU cores | per mesh GPU, 1 V100 (s/mesh) | 10^4 wall, 1 V100 | O(N^2) pairs at 10^4: CPU 1 thread / GPU |
|---|---|---|---|---|---|
| FORMA-DN | 7.199 EPYC (MEAS.) | 75.9 min EPYC (MEAS.) | 0.247 (CPU+GPU phases in series, MEAS. Xeon) | 41.6 min (MEAS. Xeon) | 16.6 s EPYC (MEAS.) / 0.65 s (MEAS. Xeon) |
| FORMA-DGCNN | 0.819 EPYC (MEAS.) | 8.98 min EPYC (MEAS.) | 0.0069 (MEAS. Xeon) | 1.25 min (MEAS. Xeon) | 14.1 s EPYC (MEAS.) / 0.59 s (MEAS. Xeon) |
| GNM vB | 3.167 Xeon (MEAS.); 5.745 EPYC (MEAS. on 800) | 35.0 min Xeon (MEAS.); 61.6 min EPYC (PROJ. from 800) | not supported; ESTIMATE 0.15-0.35 | ESTIMATE ~25-60 min | 26.5 s Xeon (MEAS.), 86.6 s EPYC (MEAS. at 10^4 rows) / ESTIMATE < 1 s |
| FLAME 2023 vB | 1.260 Xeon (MEAS.); 2.287 EPYC (MEAS. on 800) | 13.8 min Xeon (MEAS.); 25.3 min EPYC (PROJ. from 800) | ESTIMATE 0.1-0.25 | ESTIMATE ~15-40 min | 26.5 Xeon (MEAS.), 86.7 EPYC (MEAS. at 10^4 rows) / ESTIMATE < 1 s |
| GNM std | 2.702 Xeon (MEAS.); 4.726 EPYC (MEAS. on 800) | 28.9 min Xeon (MEAS.); 50.8 min EPYC (PROJ. from 800) | ESTIMATE 0.1-0.25 | ESTIMATE ~15-40 min | 26.5 Xeon (MEAS.), 86.7 EPYC (MEAS. at 10^4 rows) / ESTIMATE < 1 s |
| FLAME 2023 std | 11.877 Xeon (MEAS.); 21.745 EPYC (MEAS. on 800) | 2.09 h Xeon (MEAS.); 3.80 h EPYC (PROJ. from 800) | ESTIMATE 0.2-0.5 | ESTIMATE ~30-80 min | 26.9 Xeon (MEAS.), 86.4 EPYC (MEAS. at 10^4 rows) / ESTIMATE < 1 s |

- GPU of FORMA: job <job> (<host>, one process, phases in series; per mesh = sum of the phases / 10^4,
  `e2e_synth/dn.json:8-17`, `dgcnn.json:8-15`). Xeon of the fits: job <job> (`synth/`). EPYC: this section.

## 9. What can be said (facts only, from sec. 8 and from the earlier measurements; POST HOC)

- **O(N^2) pairs at N = 10^4**, share of the wall time (single-threaded pairs on CPU):
  - FORMA-DN CPU 0.37% (16.6 / 4,553.5 s), FORMA-DGCNN CPU 2.6% (14.1 / 539.0 s), EPYC, MEAS.;
  - fits EPYC (pairs MEAS. at 10^4 rows, total PROJ. from 800): GNM vB 2.3%, FLAME vB **5.7%**, GNM std 2.8%,
    FLAME std 0.63%;
  - fits Xeon (MEAS., job <job>): GNM vB 1.3%, FLAME vB **3.2%**, GNM std 1.5%, FLAME std 0.36%;
  - FORMA on GPU (MEAS., job <job>): DN 0.026%, DGCNN 0.79%.
  - Hence "below 3% for all methods" does NOT hold for FLAME vB (3.2% Xeon, 5.7% EPYC); it holds for the others.
- **Break-even FORMA-DN CPU / fit** on the same node (<host>), PROJECTION: time = N x core-s per mesh / 16 + pairs
  x (N / 10^4)^2 single-threaded, fixed parts excluded. Break-even N: GNM vB ~1.3e5, GNM std ~2.2e5, FLAME vB ~4.4e5; FLAME
  std: none (the fit costs more both per mesh and in the pairs). At N = 1.3e5 an N x N matrix takes 68 GB in float32
  (FORMA) and 135 GB in float64 (fits): with the current code, which keeps the whole matrices in memory, the break-even is only
  a formula.
- **FORMA-DN on CPU vs a fit on the same hardware** (<host>, wall at 10^4): from 0.33 times (vs FLAME std)
  to 3.0 times (vs FLAME vB); 1.23 times vs GNM vB and 1.49 vs GNM std.
- **FORMA-DGCNN on CPU** costs from 2.8 (FLAME vB) to 25 times (FLAME std) less than a fit; DGCNN is on <host>, the fits on
  <host> (same node type, different node).

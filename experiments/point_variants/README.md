# Variants of FORMA without operators: status (27 October)

Plan and selection rule: `PREREG_point.md` (committed on 27/10, <commit>, before any run). Here: smoke tests, costs,
launch. Screening launched on 27/10 in parallel with the internal review (decision of the authors): section Screening.

## Files

- Code: `v3_work/trainer/point_v3.py` (pnstrat_pure, pnfourier_pure, bps_pure), `train_v3.py`,
  `tools/build_store.py --geom-only`, `ablations/c3f/train_body.sh` (arms `factorized{pnctrl,pnstrat,pnfourier,bps}pure`;
  P4 = `factorizeddgcnnpure` already existing). Tests: `v3_work/trainer/tests/test_point_variants.py`.
- `train_pv.sbatch`: geometry store copied to `/tmp` (16-27 s alone on a node, 510 s with 4 copies together on
  <host>), then `train_body.sh` (or the smoke test of part A with `PV_SMOKE=1`), code from the frozen copy `FORMA_V3_CODE`.
- `geom_stats.py`: `extent` (BPS radius from the training data), `cost` (preprocessing and forward per mesh).
- Store: `experiments/scratch/point_variants/geom_store_c3f` (26.7 GiB on shared storage, to be deleted at the end of the work).

## Smoke tests (V100, 4 CPUs, 48G; 1,172 steps, test crash at 1000, resume from last.pth; `smoke_c3f/<arm>_pv/`)

| arm | job | outcome | s/step (epochs 2-3) | code |
|---|---|---|---|---|
| P0 `factorizedpnctrlpure` | <job> | OK, resumed in epoch 4 | 0.25 | `code` (<commit>) |
| P1 `factorizedpnstratpure` | <job> | OK | 0.31 | `code` |
| P2 `factorizedpnfourierpure` | <job> | OK | 0.25 | `code` |
| P3 `factorizedbpspure` | <job> | OK, resumed in the middle of epoch 4 | 0.78 | `code_smoke_bps` (<commit>) |
| P4 `factorizeddgcnnpure` | <job> | OK | 0.285 | `code` |

The first smoke test of P3 (<job>, code <commit>) took 2.8 s/step (bounds with direct cdist, ~100 ms per mesh): cancelled
after the fix <commit>. Part A for comparison: pointnet_pure 0.24 s/step, DiffusionNet rerun 1.35-1.7.

## Cost per mesh (job <job>; dev meshes, geometry only for the timings; median (max) in ms)

| view (vertices median / max) | device | pointnet | pnstrat | pnfourier | bps | dgcnn |
|---|---|---|---|---|---|---|
| HIFI3D (9,297 / 24,399), 100 meshes | V100 | 1.0 (1.4) | 1.7 (2.0) | 1.0 (1.3) | 15.4 (28.8) | 1.0 (1.2) |
| FaceScape dev (12,378 / 32,322), 100 | V100 | 1.0 (1.6) | 1.7 (2.0) | 1.0 (1.0) | 17.8 (38.2) | 1.0 (1.2) |
| FaceVerse (27,830 / 73,618), 100 | V100 | 1.0 (1.8) | 1.7 (2.1) | 1.0 (1.1) | 30.3 (82.5) | 1.0 (1.2) |
| FaceVerse, 20 meshes | CPU × 4 | 7.1 | 12.8 | 7.1 | 1,666 (4,521) | 6.8 |

Forward on V100: 0.5-0.8 ms (dgcnn 2.5). On CPU × 4: 9-26 ms (dgcnn 150-200). Preprocessing = `sample_points` (centre,
sample or BPS token), synchronized; no disk read. BPS on CPU stays slow (exact search in float64).

## Before the screening (phase 3)

- New frozen copy from the revised commit (`code_snapshot.py make`), then for every arm
  `FORMA_V3_ARM=<arm> FORMA_V3_CODE=<copy> sbatch -p <partition> --gres=gpu:v100:1 -c 4 --mem=48G --time=<T>
  experiments/point_variants/train_pv.sbatch`, seed 1234. Estimated `--time`: 3 h (P0, P1, P2, P4), 7 h (P3).
- CPU evaluation of part A: `cpu.sbatch` does not pass `--sampling` (default `cuda_replay`); the PREREG requires `native`
  for all the point arms. The option has to be added (cpu_embed.py and cpu_calib.py already have it) and the arms have to be
  registered in `bb_compact.py` for matrix and stability.

## Screening (seed 1234, launched on 27/10 ~18:50)

Frozen copy `experiments/runs/point_variants/code_screen` from commit **<commit>** (`+modifications` = 8 files of other work,
none of the trainer). V100, 4 CPUs, 48G, the default QoS, `--requeue`.

| arm | training |
|---|---|
| P0 `factorizedpnctrlpure` | <job> |
| P1 `factorizedpnstratpure` | <job> |
| P2 `factorizedpnfourierpure` | <job> |
| P3 `factorizedbpspure` | <job> |
| P4 `factorizeddgcnnpure` | <job> |

Evaluation: `CPU_SAMPLING=native cpu.sbatch dev <arm> 1234` (afterok on the training; calibrations in
`compact/calib/<arm>_s1234`), then `cpu.sbatch paper matrix|rs --outdir experiments/runs/evidence/point_variants/screen`
(part A is not touched), then `python3 experiments/point_variants/screen_select.py` (rule of the PREREG, `selection.md`).
Regression of the pipeline (new code, only the models of part A, `--outdir .../point_variants/regression`):
matrix <job>, stability <job>, to be compared with the outputs of part A.
Dev evaluations (afterok on the training): <job>-<job> (same order as the arms); matrix <job> and stability <job>
(afterok on all the evaluations), outputs in `experiments/runs/evidence/point_variants/screen/`. The first ones (<job>-81) were
cancelled before starting: fixes from the internal review (commit <commit>, native sampling mandatory and
label `<arm>native`). The node <host> is excluded (launch failed, job <job>).

**Regression of the pipeline** (code <commit>, only the models of part A; jobs <job>-71, `point_variants/regression`):
stability (`summary_xdisc.csv`, `deltas_xdisc.csv`) identical byte by byte to part A; matrix: `spearman.csv`,
`deltas.csv`, `non_applicabili.csv` of part A are an exact PREFIX of the new ones and the replicates of the 4 dev views
are identical. In addition only 184 + 426 + 48 rows of the FaMoS TEST domain (appended at the end, `replicas_famos.npz`):
no commit on `experiments/full_matrix` since then, so FaMoS inputs appeared after the matrix of part A (12:27);
FaMoS does not enter the PREREG. `test_backbone.py` with the new tolerance: OK (job <job>).

## Outcome of the screening (28/10, rule of the PREREG, `screen_select.py`; jobs <job>-69, <job>-94)

| arm | FR hifi3d | SR hifi3d | FR facescape | SR facescape | FR faceverse | SR faceverse | S | min(cell - DN) | constraint | stab. FaceScape (d_F, d_P) |
|---|---|---|---|---|---|---|---|---|---|---|
| DN rerun (mean of 3 seeds) | 0.711 | 0.616 | 0.653 | 0.757 | 0.302 | 0.288 | 0.5545 | | | |
| pure PointNet (mean of 3 seeds) | 0.708 | 0.615 | 0.459 | 0.556 | 0.304 | 0.289 | 0.4884 | | | |
| factorizedpnctrlpure | 0.729 | 0.628 | 0.439 | 0.560 | 0.299 | 0.292 | 0.4911 | -0.214 | NO | 0.853 (0.811, 0.896) |
| factorizedpnstratpure | 0.715 | 0.602 | 0.477 | 0.557 | 0.272 | 0.258 | 0.4803 | -0.200 | NO | 0.883 (0.847, 0.918) |
| factorizedpnfourierpure | 0.674 | 0.515 | 0.392 | 0.426 | 0.273 | 0.283 | 0.4271 | -0.331 | NO | 0.786 (0.783, 0.788) |
| factorizedbpspure | 0.734 | 0.595 | 0.569 | 0.623 | 0.225 | 0.225 | 0.4952 | -0.134 | NO | 0.880 (0.886, 0.875) |
| factorizeddgcnnpure | 0.738 | 0.639 | 0.594 | 0.646 | 0.329 | 0.323 | 0.5448 | -0.111 | NO | 0.924 (0.925, 0.924) |

- P0 within the range of pointnet_pure +- 0.03 on FaceScape FR and SR: YES
- arms meeting the constraint: none (winner below the constraint at screening)
- winner: factorizeddgcnnpure (S 0.5448); to 3 seeds: ['factorizeddgcnnpure']

Confirmation with 3 seeds of `factorizeddgcnnpure` (the only one: BPS, second, is at −0.050 of S): training <job> (s2345) and <job>
(s3456), dev <job> and <job>, matrix <job> and stability <job> in `point_variants/confirm`; then
`screen_select.py --outdir experiments/runs/evidence/point_variants/confirm --confirm factorizeddgcnnpure`.

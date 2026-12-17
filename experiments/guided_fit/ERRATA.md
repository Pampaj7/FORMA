# Errata and provenance (FORMA-guided fit)

- 30/10/2026, G0 (found by the internal review): `G0_repro.json:2-4` and `G0_pilot.json:2-4` declare commit `<commit>`, but they were
  produced by jobs <job> and <job> with the code later committed WITHOUT changes in `<commit>` (`gf_g0.py`, `gf_opt.py`,
  `gf_embed.sbatch` were not yet tracked; `gf_common.py` already had the line of `experiments/baselines_mm` committed there).
  The code that produced them is that of `<commit>`. From now on `gf_common.stamp()` writes the commit, `pulito` and the sha256 of
  `gf_*.py` and `*.sbatch`, and refuses to run with uncommitted code in `experiments/guided_fit/`.
- 30/10/2026: `probe.py` (probe of job <job>, G0 (a)) moved from `experiments/runs/guided_fit/` (outside git) to
  `experiments/guided_fit/probe.py`; reference updated in `G0_map.md`.
- 30/10/2026: the B0 checkpoints of G0 (`ckpt_b0*.pt`, without fingerprint) were deleted: `gf_opt.optimize` now
  refuses a checkpoint without the configuration fingerprint. Re-running `gf_g0.py pilot` redoes them from scratch (same z:
  the "const" schedule leaves the update unchanged).
- 30/10/2026: the message of commit `<commit>` attributes `G1prep_vb_ref.json` to job "about <job>": the job is <job>.

> English translation of the original protocol file experiments/runs/evidence/trainer_v3/ablation_protocol_amendment_2026-10-09.md; original SHA-256 71488f03aa4b04f7e912b0d86ba04f9cfe08974da73032486fa2870b4e23f3cf. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Ablations of trainer v3: amendment of 9 October 2026 (loss arm `loginv`, limitation of `ugtmix`)

Written on 2026-10-08 at 22:45 UTC, at the request of the lead author after the internal review,
BEFORE launching the new arm and before any number of the ablations: at this time no arm has an EMA checkpoint or an
evaluation (the five arms started on 2026-10-08 at 21:35 UTC and are at epoch ~18 of 72; only the online evals of the
training exist, which do not enter the rule). The original protocol (`ablation_protocol.md`, sha256
`b68df254bdaeca12d6f705f4033be649c6d30df4e08b766646ca524019354f13`, rechecked now) stays unchanged. The fingerprint of
this file is in `ablation_protocol_amendment_2026-10-09.sha256`.

## 1. Added arm: `loginv`

Reason (internal review, 9 October): the drop of e108 from the global to the local graded distance is larger than
that of the baselines, and the advantage of e108 lies only in the decile of the most distant pairs. It is the symptom
expected from a loss on absolute distances (v2 stress), which a relative loss (log residuals) could correct. The
previous conclusion "the loss should not be changed" is withdrawn until this arm answers.

| arm | flags with respect to ctrl | question |
|---|---|---|
| loginv | `--loss log+inv` | relative (log) loss with scale anchor and invariance term in place of the v2 loss |

- Weights: the defaults of `train_v3.py`, the same as in the passed anti-collapse test
  (`a100/anti_collapse_loginv_log.json`, empty `extra`): `--lambda-scale 1.0 --scale-target 1.0 --lambda-inv 1.0
  --log-huber-delta 0.25 --log-eps 1e-6 --log-eps-gt 1e-4 --log-pair-mode all --w-cross 1.0`. None is chosen by
  looking at the ablations.
- Everything else IDENTICAL to ctrl: same launch line as `v3_work/trainer/ablations/c3f/train_body.sh` (same data,
  split, spec, blocks, order, seed 1234, recipe v1, EMA 0.999, maxabs GT `c3f/gt.npz` with `--gt-keep-scale`), same
  steps (T = 21,096, S = 293, checkpoints and eval at steps 10,548 and 21,096), same shared operator store
  (`/tmp/forma_v3_store_c3f` on <host>, job 1062011), same eval (`c3f/eval.sbatch`, same pipelines and same sets).
  Run dir `ablations/c3f_runs/loginv`.
- The recipe flags that concern only the v2 loss (`--lambda_subject`, `--lambda_mesh`, `--lambda_rank`,
  `--rank_*`, `--use_id_loss`, `--lambda_id`) stay on the line but have no effect: `log+inv` replaces the whole v2
  loss (stress, rank and identity). The arm therefore compares the v2 loss PACKAGE with the log+inv package, not a
  single term.

**Adoption rule:** the same as for the other arms, against ctrl and with the same measures: dev score at the last EMA
checkpoint up by AT LEAST +0.03 with the paired 95% CI of the difference excluding 0, and none of the other metrics
(HIFI3D graded maxabs GT, HIFI3D graded unified GT, FaceVerse with expressions rank-1) down by more than 0.05 (point
estimate). Otherwise the v2 loss stays. `loginv` is judged on its own against ctrl (a different axis from
area/arearobust/bal/ugtmix): the adoption of another flag does not depend on this arm and vice versa; the combination
of two adopted flags is not tested in this round.

## 2. Declared limitation of `ugtmix` (scale confounder)

`ugtmix` uses the unified GT `c3f/gt_unified.npz` (divided by the GLOBAL maximum, `mm_per_unit` 14.16) with the margins
of the v2 loss fixed in GT units (`--rank_margin 0.05`, `--rank_tau 0.02`) and the stress on absolute distances. The
per-domain medians of the unified GT do not coincide with those of the per-domain maxabs GT, so with the same flags the
margins and the stress weigh differently from ctrl and differently across domains: it is the same scale confounder
reported for the unified GT in the evaluations.

A CALIBRATED unified GT (per-domain medians aligned to the maxabs one,
`datasets/UNIFIED_GT/train/gt_unified_bfm_ict_gnm_calib.npz`) is being prepared separately, but at
22:42 UTC on 8 October the file does not exist, and `ugtmix` (job 1061984) has been running since 2026-10-08 21:35 UTC:
the arm is NOT changed. Consequence declared now: an outcome of `ugtmix` different from ctrl (in one direction or the
other) is not attributed to the choice of the GT as target alone, because it is confounded with the effective scale of
the margins. Should `ugtmix` pass the adoption rule, the adoption is suspended until an arm with the calibrated GT
(same line as `ugtmix`, only the GT changed) confirms it with the same rule.

`loginv` does not have this problem in the same form: it uses the maxabs GT of ctrl, and its loss is in log with a
median offset, hence invariant to a global scale of the GT (only `--log-eps-gt` remains as an absolute scale).

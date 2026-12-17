> English translation of the original protocol file experiments/runs/evidence/trainer_v3/ablations/k_ablation/PROTOCOL_amendment_1.md; original SHA-256 e74f66c0e95b1d05b9c278f2770066d7ec9e681b48d03a4b223f256981877c71. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# k_eig ablation, amendment 1 (10 October 2026): only k64 against k128

Decision of the authors, relayed by the lead author on 10 October at about 16:20 UTC: **k256 is not tried**. This
amendment replaces the rule of `PROTOCOL.md` (sha256 8b775a93..., commit <commit>), which stays unchanged.

**This is not a preregistration.** When it was written, its author had ALREADY computed and read the FR/SR/maxabs numbers of k64 and
k128 (`results.md` generated at 16:10 UTC with the ladder rule of `PROTOCOL.md`, which gave k* = 64). The rule below is
the one indicated by the lead author, not chosen by the author of this amendment after the numbers; it must nevertheless be read as a rule
declared a posteriori.

## What changes

- Arms: only robal_k64 (training 1065295) and robal_k128 (training 1065293). No k256: no store, training or eval.
- Evaluation: unchanged (rows, GT FR, SR and maxabs, mask, 1,000 per-subject bootstrap replicates and seeds of
  `fact_paired.py`; checkpoint e072 primary, e036 descriptive). Paired delta: k64 - k128.
- **Rule:** **k128 stays the baseline choice.** k64 is adopted only if **in all** nine cells (HIFI3D, FaceScape dev,
  FaceVerse x FR, SR, maxabs) the delta k64 - k128 is **>= -0.03** (point estimate). The reason to adopt it would be
  speed (s/step), which is reported but does not enter the criterion.
- My assumption: the margin applies to the point estimate, like the criterion "without losing more than 0.03" of
  `PROTOCOL.md`; the lower bound of the CI is reported alongside. A single seed (1234): what is said in `PROTOCOL.md`
  applies.

> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D_amendment_1.md; original SHA-256 fdfd1a1c7605f19805945af975267e1c32712118fa86d299f3b6442c3e974601. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D, amendment 1 (before the numbers): evaluation-only CI in D2, probe details

Written on 11 October 2026 after the protocol (`PROTOCOL_D.md`, sha256 `b9f5378a...`, commit
<commit>) and while the code was being written, BEFORE any number of D1 or D2 (no new Spearman, embedding or fit has
been computed). It does not change sets, rows, seeds, rules or thresholds of the protocol: it adds a descriptive column
and specifies two implementation details of the probe that the protocol left implicit. The sha256 fingerprint is in
the message of the commit that introduces it and in `PROTOCOL_D_amendment_1.sha256`.

## 1. D2: evaluation-only CI (descriptive, outside the rule)

In the bootstrap of the whole procedure (sec. 4 of the protocol) each replicate draws 100 subjects with replacement:
the distinct subjects are about 63 and each training fold has about 32 of them (with weights summing to about 50),
against the 50 distinct subjects of the point estimate. A probe trained on fewer distinct subjects orders worse: the
protocol CI is therefore shifted downwards with respect to the point estimate (conservative, on top of the split
variability already declared). Added, **descriptive only**, is the evaluation-only CI: FIXED out-of-fold predictions
of the 50 splits of the point estimate; 1000 replicates of per-subject counts `bincount(default_rng(SeedSequence([20261117, b]))
.integers(0, 100, 100))`, the same for all splits; per replicate, rho weighted c_a c_b on the test rows of each fold,
mean over the 100 folds; 95% percentile CI of the delta probe - reference. Columns `delta_evalci_low`,
`delta_evalci_high` of `d2_probe.csv`. **R3 stays with the protocol CI**; if the two CIs lead to different readings,
this is written down.

## 2. Probe details

- Inner CV: feature standardization and PCA basis are those of the outer training fold (the inner validation subjects
  are in the basis, so the error on the scores is the error on the whole vector); the inner CV only chooses lambda.
- Bootstrap: the 2-fold split divides the DISTINCT drawn subjects in half (integer part and remainder); the weights
  c_s enter standardization, PCA, ridge and inner CV (inner folds on the distinct subjects); test rows with both
  subjects in the test fold, weight c_a c_b.
- Check K1: the split of repetition r comes from `SeedSequence([20261116, r])`, the permutation of the targets among
  the training subjects from the same generator.

## 3. D2: the expected value of K1 was wrong

The protocol says "K1 permutation: expected rho ~ 0". This is wrong, as shown by the synthetic test in
`experiments/diagnostics/test_diag.py` (fake data, no evaluated data; job 1067961): a ridge trained on permuted targets is
still a LINEAR map of the embedding, and the distances between its predictions are a projection of the distances
between the embeddings, which partly preserves their order (test: rank-8 signal, true probe rho 0.99, permuted probe
rho 0.78). K1 is therefore **not** a leakage check: it is reported as the reference "linear reading without the right
supervision" (the true probe must be above it, no threshold). The absence of leakage of the test subjects is
guaranteed by construction (disjoint training and test subjects: checked in the code at every fold) and is tested on
the fake data (noise-only input: probe rho close to 0, test in `test_diag.py`).

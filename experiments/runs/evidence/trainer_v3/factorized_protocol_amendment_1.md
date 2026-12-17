> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol_amendment_1.md; original SHA-256 15482ead596e43660907127cb6f3deab61e408dd8a058ed82004f72d451b38a1. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# factorized_protocol.md, amendment 1 (9 October 2026, ~12:50 UTC, BEFORE any training step)

Original protocol unchanged (sha256 `514f10e154c6add3aacf468cf22d94d5cb8678f7d5a31e21752a5f452e1acfa4`). Status at
this time: no run of the protocol has taken a step (C3F waiting for the rebuilt store; C3M 1062766 stopped during the
staging of the first block and relaunched with this amendment). E12 caveats after `READY`:

1. **BFM out of the size loss.** The original REMESH meshes are similarity-normalized one by one (CV of the BFM size
   1.9%): the BFM S_i are not true sizes. In `factorized` the MSE on s has weight 0 on the BFM identities
   (`--size-mask-domains bfm`, C3F and C3M); u (shape loss) and the data are unchanged.
2. **Centroid term.** With FR (per-identity robust rigid alignment) d_FR^2 = ||c_i - c_j||^2 + (S_i - S_j)^2 +
   S_i S_j d_P^2 holds: the derived distance d_F omits ||c_i - c_j|| (relative error median 0.5%, p95 7.5%, E12).
   Choice (b): d_F is evaluated as it is against GT-FR, a declared approximation. Reason: a branch for c under the
   scale augmentation has no defined target (c depends on the rigid alignment to mu, which does not scale with a); an
   arm with the c branch is a separate proposal, not this protocol.
3. `--gt-keep-scale` in all runs (calibrated FR has maximum 1.30, calibrated SR 1.02; raw SR 1.0): already so.
4. Global input verified: area(X) x L0^2 = area_mm2 (rel err <= 1.3e-8) and X = u_d R_d V_raw / L0 within
   1.5e-5 mm (tests/test_factorized.py); run logs: "ingresso globale ... L0 100 mm" ("ingresso globale" = global input).

Primary metric unchanged: Spearman of the derived form distance (d_F) against the evaluation GT-FR, HIFI3D
`nocrop_cross`, rule as in the protocol.

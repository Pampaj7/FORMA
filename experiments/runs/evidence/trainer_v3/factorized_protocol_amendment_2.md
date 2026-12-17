> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol_amendment_2.md; original SHA-256 57c6878b9c6a8056b0b2ed16e629d2df8d82e5c28780152a3fbf81afa7d69ce8. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# factorized_protocol.md, amendment 2 (9 October 2026, 13:15 UTC, BEFORE any number from the protocol runs)

Protocol (`514f10e1...`) and amendment 1 (`15482ead...`) unchanged. Status: the C3F runs have not started (store being
built); the C3M run 1062932 was stopped after the staging of the first block, before any epoch or eval line, and
relaunched with this amendment.

**Dropout 0 in all protocol runs** (`factorized` and `ctrlfr` C3F, `factorized` C3M): `--dropout 0.0` instead of the
recipe's 0.1. Reason, from the short stability run on the test data (job 1062802, NOT a protocol run): on the TRAINING
BFM meshes the error of s with respect to log S_i is -0.21 in eval mode and ~0 in train mode (-0.002 with and without
latent noise; `factorized/short_1062802/`, check `mode_check`): the encoder dropout changes the features non-linearly
between train and eval, and a size scalar that must be accurate to 1% does not tolerate it. Also applied to `ctrlfr`
so that the factorized versus ctrlfr comparison does not depend on dropout. Declared consequence: compared with e108
(dropout 0.1) the runs also differ in regularization.

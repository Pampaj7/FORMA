> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol_amendment_3.md; original SHA-256 6d282ad3e73b31a28a263c819fbc592f93f8c6a18aff5cb90cf157bf76a885ed. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# factorized_protocol.md, amendment 3 (9 October 2026, 14:12 UTC, BEFORE any number from the protocol runs)

Protocol and amendments 1-2 unchanged. No protocol run has produced eval lines so far (C3F not started, C3M without
online eval). By decision of the lead author an arm is added:

**`factorized2`** (C3F, s1234 and s2345, 1 A100 each; same line as `factorized`: GT-SR x kappa for u, E12 log S_i for
s with BFM at weight 0, arearobust + bal, global input, scale 0.8-1.25, dropout 0, 21,096 steps, eval at 10,548 and
21,096) with the head `--head factorized2` (`factorized_v3.FactorizedNormEncoderV3`): from the global input X, c and
R = barycentre and centroid size weighted by robust area (weights `smooth`), Xn = (X - c) / R;
u = f(Xn) invariant by construction, s = log(R x L0) + delta(Xn) equivariant by construction (delta, last layer at
zero, corrects for the support). Reason: in the short run (`factorized.md`, sec. 5) the invariance of u in `factorized`
was only partial. Numerical check without training (`tests/test_factorized.py`, `factorized/units_f2.json`): a in
{0.8, 1, 1.25} with translation, |s(aX + t) - s(X) - log a| <= 5.0e-7 and |u(aX + t) - u(X)| <= 6.7e-8.

Evaluation identical to the other arms (FR with the derived distance, SR, maxabs, FaceScape dev, FaceVerse, FaMoS
TEST, NoW with u). Rule: the same as in the protocol, for factorized2 as for factorized; in addition
factorized2 - factorized (same seed) is reported, descriptive.

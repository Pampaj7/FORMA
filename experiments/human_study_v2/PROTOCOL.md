> English translation of the original protocol file experiments/human_study_v2/PROTOCOL.md; original SHA-256 e3863ad74e6fe166cb222fb2298193449dcf3e2d5ca9c92517ec5f9fd9a649b1. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`. Archive edit: two references to files not included (the study page and the hash file) are reworded; the hash is in `PROTOCOLS.md`.

# Human study v2: protocol (9 October 2026, revision 4, BEFORE any human response)

No response to v2 exists: the study page (not included in this repository) has never been distributed, and the
only responses analysed are the simulated ones. The previous revisions, all discarded before collection:
- 1 (`0c7ed04d...`): BFM REMESH;
- 2 (`9336b3aa...`): GNM, 2 strata;
- 3 (`99a2c1db...`): 60 trials, judged with objections by an internal review.

Revision 4 changes:
- the session, reduced to about 20 trials at the authors' request;
- the page, redesigned;
- the inference, with a fixed-sequence (cascade) test and a calibrated threshold;
- the readings of `F_vs_size` and `S_vs_maxabs`, one each;
- the power statement;
- the consent, which now also declares `localStorage`.

The SHA-256 of this file is listed in `PROTOCOLS.md` at the root of the repository. Every later change goes into a dated amendment at the end, without
looking at the data.

## 0. Purpose and declared readings

Arbiter (b) of `paper/PLAN_MASSIVE.md` §19: what drives human similarity judgement between 3D faces.

| order | stratum | reading if q > 0.5 | reading if q < 0.5 |
|---:|---|---|---|
| 1 | `F_vs_S` (primary) | **size matters for perceived similarity** | size does not matter (in favour of S) |
| 2 | `F_vs_size` | at nearly equal size, form matters | at nearly equal size, size decides |
| 3 | `S_vs_maxabs` | the Procrustes shape is closer to human judgement than maxabs | maxabs is closer to human judgement than the Procrustes shape |

q is the share of responses that side with the first GT of the stratum. Three caveats on the reading:
- `F_vs_S` does not distinguish F from "size only" ("size only" sides with F in 100% of the stratum): its reading is
  only "size matters".
- F is attributed only from the joint pattern: `F_vs_S` > 0.5 and `F_vs_size` > 0.5.
- In `S_vs_maxabs` there is a single reading per direction. The most likely mechanism of an outcome q < 0.5, namely that
  maxabs in effect normalises for height, is discussed as a limitation (Sec. 7), not as a second reading.

Below the declared power (Sec. 6) a non-significant outcome is reported with its CI, not as "no
difference".

## 1. Stimuli

- **Domain: GNM Head v3.0** (Apache-2.0 on code and weights; cited in the page). 100 identities sampled with
  z ~ N(0, 1) on the 170 `head_*` modes, seed 1234, in the metric frame of the model. CV of the centroid size of the
  region 5.3%.
- **Render geometry:**
  - GT-F frame of E12, then the robust per-identity rigid alignment to mu (the same as GT F); never a per-mesh
    scale;
  - triangles of `hockey_mask` ∩ `skin_exterior` plus `eye_exteriors`;
  - a single orthographic camera, views at 0, 45 and 90 degrees;
  - uniform grey and fixed light.
- **Image:** vertical strip of 3 views, **512 x 1544 px for all faces**, 2.327 px/mm. Frontal height
  of the face from 345 to 467 px. Height in px against mm: r = 0.99998, maximum error 0.64 px.
- **In the page:** the three strips of a trial have the same CSS width (a single variable, `--col`), and
  therefore the same magnification.
  - On load the page checks that EVERY image measures exactly 512 x 1544 (`meta.image_px`): a single
    different image stops the study (verified in V8).
  - On a phone the columns stay three and each stacks the three views vertically, at the same scale for all
    faces.

## 2. GT

Unchanged (`gt_v2.py`, functions of `v3_work/canonical_gt/cgt.py`):
- **F:** robust per-identity rigid alignment, in mm;
- **S:** the same, centred and scaled to the centroid size of mu;
- **maxabs:** legacy;
- **"size only":** |Δ log CS|;
- **recorded secondary ones:** EDM, EDM_s, unified, F_rig_ls, F_pure, "height only".

## 3. Triplets (`select_triplets_v2.py`, `STRATA`, seed 1234)

Pool of 485,100 triplets. In each stratum the two GTs are opposite, each with relative margin ≥ 0.10. Triplets are drawn
at random among the 3n with the largest minimum margin. A subject appears in at most 25 tests; all 100 are
used.

| stratum | triplets in the pool | trials per session | constraints | minimum margin (median / min) | size contrast \|Δ d_size\| |
|---|---:|---:|---|---|---|
| `F_vs_S` | 200 | 12 | none | 0.46 / 0.43 | 0.124 (0.076-0.200) |
| `F_vs_size` | 80 | 3 | \|Δ d_size\| ≥ 0.02 | 0.59 / 0.55 | 0.025 (0.020-0.056) |
| `S_vs_maxabs` | 80 | 3 | \|Δ d_size\| ≤ 0.01; F and "size only" at 50% | 0.26 / 0.11 | 0.007 (0.000-0.010) |

**Composition of the strata** (share of the triplets in which the GT sides with the first one of the stratum):
- `F_vs_S`: EDM, "size only" and "height only" side with F (99-100%); unified and maxabs with S (0-5%).
- `F_vs_size`: S, maxabs, unified and EDM side with F (99-100%).
- `S_vs_maxabs`: F 0.50 and "size only" 0.50, balanced; "height only" 0.36.

**Visibility of the contrast in `F_vs_size`.** The size contrast (2-5%) is worth about 10 px of face height
in the image. On screen it is about 7 px on desktop (column of about 360 px) and about 2 px on a phone (column
of about 120 px): probably below the visual threshold. This is why the reading is "at nearly equal size".

**Controls and practice:**
- 30 unanimous controls on F, S, EDM, unified and maxabs, with margin ≥ 0.40 on each;
- 6 practice triplets, disjoint from the controls.

Fingerprint of the triplets shown: **`triplets_hash` = `1b116bc49c39c436`**.

## 4. Session and page

- **Sequence:** 2 practice trials, a transition screen, then 18 tests and 2 controls, one per block of
  9. In total 22 screens, about 4 minutes.
- **Composition of the tests:** 12 `F_vs_S`, 3 `F_vs_size` and 3 `S_vs_maxabs`, drawn at random from the pool of each stratum
  with a seed given by the participant code. The set of participants covers the whole pool.
- **Why 12/3/3:** the power of `F_vs_S` changes little between 12 and 18 trials each (exploration at alpha 0.05, conservative case, N for 80%:
  50 with 12 or 14, 40-50 with 18; at the calibrated threshold 0.04 the chosen design needs 60); the pool matters more, 200 triplets are better than 100. The 6 remaining trials keep
  the two secondary strata alive as estimates.
- **Page:**
  - a single typeface (Inter, Google Fonts), neutral palette, light and dark theme with `prefers-color-scheme`;
  - progress bar, large Left / Right buttons, keys ←/→ and 1/2, click or tap on the face;
  - final page with the participant code.
- **Text:** neutral. The question is "Which face is more similar to the reference face?" and the only instruction is
  "Ignore light and shadows". The word "shape" does not appear, and the common rendering ("grey material, same lighting, same
  camera") is stated only once.
- **Consent:** lists what is recorded (choices, times, browser, window size, DPR) and the note in
  `localStorage` (progress and "already taken part" flag). It declares that fonts and the sending of the answers go through Google, and cites GNM
  Head.
- **Double participation:** after the answers are sent successfully, the same browser shows "already taken part".
- **Payload:** `study_version: "v2"`, id `v2_*`, `triplets_hash`.

## 5. Analysis (`analyze_v2.py`), fixed now

- **Inclusion:** `study_version == "v2"` and `triplets_hash == 1b116bc49c39c436`. A repeated code counts once.
  Practice trials do not count.
- **Exclusion:** at least one error on the 2 controls, or no control seen. With 2 controls the rule "at
  most 1 error out of 4" of v1 becomes "no error out of 2" (`--max-control-errors 0`).
- **Statistics:** in each stratum the share q of responses with the first GT, with H0 q = 0.5. The standard error is
  the one for a crossed participants x triplets design, V = V_P + V_T - V_0 (Owen 2007), with a bootstrap of 2,000
  replicates over the participants and the triplets SEEN in the stratum, seed 1234. p and 95% CI are read on a
  Satterthwaite t.
- **Fixed-sequence test** (gatekeeping, order of Sec. 0): each stratum is tested only if the previous one rejected
  H0, each at the calibrated nominal threshold **0.04**. The overall error stays ≤ alpha without splitting it.
- **Calibration before the data** (`power_v2.py`): under H0 the empirical alpha is measured at the thresholds 0.025-0.05 in
  84 conditions (3 strata, sd between participants 0.5 and 1.0, sd between triplets 0 and 0.8, N from 15 to 120, 4,000
  studies each). The calibrated threshold is the largest one with empirical alpha ≤ 0.05 in ALL conditions:
  **0.04** (empirical maximum 0.050; at 0.05 the maximum would be 0.061).
- **Secondary, descriptive:**
  - CI over participants only and sign-flip p (whose real alpha reaches 0.19 with heterogeneity between
    triplets);
  - overall agreement per GT and paired differences;
  - majority per triplet and Fleiss' kappa.
- **Sample size:** target **60 retained participants** (Sec. 6). A single confirmatory analysis, when the target is
  reached or at closure. Before then only participants and exclusions are counted.

## 6. Power (`power_v2.py`, `power_v2.md`), at the calibrated threshold

Simulation with the same test:
- 12 trials on 200 triplets (`F_vs_S`), 3 on 80 and 3 on 80;
- logit effects per participant with sd 0.5 or 1.0, and per triplet with sd 0 or 0.8;
- 1,000 studies per cell.

**Conservative case:** sd 1.0 between participants and 0.8 between triplets. N retained:

| q | differential | F_vs_S 80% | F_vs_S 90% | F_vs_size 80% | S_vs_maxabs 80% |
|---:|---:|---:|---:|---:|---:|
| 0.575 | 0.15 | 100 | 150 | 300 | 300 |
| 0.6 | 0.20 | 60 | 70 | 120 | 120 |
| 0.65 | 0.30 | 25 | 30 | 50 | 50 |
| 0.7 | 0.40 | 15 | 20 | 25 | 25 |

**80% power holds for differentials ≥ 0.20 (q ≥ 0.60) on `F_vs_S`; below that, only a confidence
interval.** The secondary strata, with 3 trials each, serve as estimates with CI: they have 80% only for
differentials ≥ 0.30, and at N = 60 their power at 0.20 is 0.57 (F_vs_size) and 0.56 (S_vs_maxabs).

**Planning differential: 0.20.**
- In v1 the per-response agreement was 0.619 (LPIPS) against 0.488 (maxabs), a differential of 0.13, with margins
  about 3 times smaller than these.
- In `F_vs_S` the size contrast is large: 0.124 in log of the centroid size, i.e. about 50 px of face
  height in the image.

## 7. Limitations declared now

- **A single domain, synthetic** (GNM).
- **Height in `S_vs_maxabs`.** "Height only" sides with maxabs in 64% of the stratum: someone judging by face height
  alone would push q below 0.5. The simulated participant following "height only" gives q about 0.46. An outcome
  q < 0.5 remains "maxabs closer to human judgement"; that the mechanism is height is a hypothesis, not a
  conclusion of the study.
- **Contrast of `F_vs_size`.** It is perhaps invisible (Sec. 3); this is why the reading is "at nearly equal size".
- **Size judged by comparison.** It is visible only by comparing the three faces, with the same camera and magnification.
- **Robust rigid alignment in the renders,** like GT F.
- **Double participation.** The flag in `localStorage` does not prevent taking part from another browser.
- **Few controls.** With 2 controls the exclusion is coarser than that of v1.

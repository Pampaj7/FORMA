> English translation of the original protocol file experiments/runs/evidence/e1/protocol_amendment_2.md; original SHA-256 4eae8b24c6a7fb3ee2ed89a69b15881707d1463a27b7f444b74e91fd7bb627b4. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# E1, amendment 2: C3F-UGT with the CALIBRATED unified GT (9 October 2026, before any number of the new cells)

It is added to `protocol.md`, `protocol_amendment.md` and `note_tecnica_gradvec.md`, which stay unchanged.

**Reason (internal review).** The margins of the loss are in GT units (`--rank_margin 0.05` etc.), and the
unified GT has another scale. Without calibration, C3F-UGT against C3F would mix the content of the GT with its scale.

**Status at the time of writing:**
- C3F-UGT (1061850) had not started yet; it was kept on hold (`scontrol hold`) until the check.
- No new cell has an evaluation number yet.
- C2F, C3F and C2F-GNM have been training since 17:15 UTC on 8 October. They use the maxabs GT and do not change.

**Calibration** (`experiments/evidence/e1_factorial/e1_calib_ugt.py`, job 1062071):
- For each domain d, f_d = median of the run's maxabs GT / median of the unified GT, on the within-domain block. Exact
  medians over the pairs i < j, all subjects of the domain.
- The cross-domain pairs (which the trainer with single-domain batches does not read) are scaled by sqrt(f_d1 f_d2).
- Factors:

  | domain | maxabs median | unified median | f_d |
  | --- | --- | --- | --- |
  | BFM | 0.3452 | 0.2808 | 1.2294 |
  | ICT | 0.2311 | 0.2531 | 0.9134 |
  | GNM | 0.3001 | 0.2931 | 1.0241 |

- File: `datasets/UNIFIED_GT/train/gt_unified_bfm_ict_gnm_calib.npz` (+ `.json`, maximum 0.967).
- Check with the trainer's loader (`check_calib.json`, ok):
  - names and indices of train, held-out and online eval identical to the GT of the run;
  - no non-finite value, diagonal 0, symmetry;
  - ratio calibrated / unified = f within 1e-7;
  - per-domain medians again equal to the maxabs ones.

**Cells:**
- **C3F-UGT** uses the CALIBRATED GT. It is the cell of the question declared in `protocol_amendment.md`, section 4,
  which stays unchanged (C3F-UGT - ICP+Chamfer, unified GT of HIFI3D). Per domain the calibration changes only the
  scale, not the order of the distances: the evaluation Spearman does not depend on it.
- **Non-calibrated C3F-UGT** (`c3fugtraw`, original unified GT): added to the queue, at low priority.
  C3F-UGT - non-calibrated C3F-UGT is the effect of the scale; descriptive, no rule.

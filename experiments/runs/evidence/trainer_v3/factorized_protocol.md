> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol.md; original SHA-256 514f10e154c6add3aacf468cf22d94d5cb8678f7d5a31e21752a5f452e1acfa4. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Training on "form" (E12 GT-FR): protocol declared before the numbers

Written on 9 October 2026 at 12:00 UTC at the request of the lead author, BEFORE launching any
run of this protocol and before the E12 training GTs exist (`datasets/CANONICAL_GT/train/`, being produced: no
training number on FR/SR exists). The sha256 fingerprint is in `factorized_protocol.sha256`; every change goes into a
dated amendment. Code and definitions: `experiments/runs/evidence/trainer_v3/factorized.md`.

## Declared question

**Does a model trained on form get close to NICP with the FR GT?** Reference (E12, `experiments/runs/evidence/e12/summary.md`
sec. 5, HIFI3D `nocrop_cross`, GT "F + robust rigid" = FR): NICP P2Tri 0.367 [0.289, 0.449], ICP + Chamfer 0.325,
e108 (current model, size-blind) 0.194 [0.110, 0.282], Chamfer eval 0.155.
Secondary question: is changing the GT and the input enough (ctrl-FR), or is the factorization needed (factorized)?

## Arms

All: trainer v3, `--area robust --area-robust smooth` (arearobust) + `--sampler balanced --domain-alpha 0` (bal),
input at global scale (`--input-norm global`, mm in the frame of the E12 GT-F, L0 = 100 mm, scale tables from
`tools/build_scale_table.py`), recipe v1 of the at-scale run, EMA 0.999, sequential forward with `--fast-data`.

| run | data | head and GT | hardware |
|---|---|---|---|
| `factorized` s1234, s2345 | C3F subset (split_c3f, rebuilt C3F store), T 21,096, S 293, eval at 10,548 and 21,096 | `--head factorized`: u on raw E12 GT-SR x kappa, s on log S_i (E12 centroid size, mm), `--scale-aug 0.8,1.25`, `--lambda-size 1` | 1 A100 each (<qos>, requeue) |
| `ctrlfr` s1234, s2345 | as above | standard head (z), CALIBRATED E12 GT-FR (per-domain medians on maxabs) | 1 A100 each |
| `factorized` C3M | split of the at-scale run (65,600 identities, 64,400 for training), spec of the at-scale run (K 46), T 60,000, S 293 per rank | as factorized C3F | DDP on 6 L40S of <host> (QoS normal) |

- **kappa** (dimensionless GT-SR; the margins of the v2 loss, 0.05 and 0.02, are in GT units): the geometric mean of
  the E12 per-domain calibration factors for SR (`gt_sr_bfm_ict_gnm_calib.json`, `factor`), ONE value for all domains
  (so that d_P = ||u_i - u_j|| x dP_per_unit / kappa stays in absolute units). It is computed from the E12 json files
  before launch and written into the launch line; no value is chosen by looking at results.
- The second seed changes `--seed` and the `block_seed` of the spec (policy of the at-scale run), nothing else.
- C3M is a first taste of the massive run: descriptive, outside the rule.

## Model distances

- `factorized`: **d_F = sqrt((S_i - S_j)^2 + S_i S_j d_P^2)**, S = exp(s) (mm), d_P = ||u_i - u_j|| x dP_per_unit / kappa
  (chord between pre-shapes at unit centroid size; Dryden and Mardia, exact form). Also reported: d_P against SR and
  |delta s| against FR.
- `ctrlfr`: ||z_i - z_j||.
Per pair of meshes of different subjects and different topologies without crop, averaged per subject pair (as in the
E12 `nocrop_cross`), EMA weights of the last checkpoint (21,096 steps).

## Evaluation

- **Primary:** HIFI3D, 100 subjects from `select_subjects(..., 1234)`, `nocrop_cross`, Spearman with **GT-FR**
  (`datasets/CANONICAL_GT/eval/hifi3d_fr.npz`), 95% CI by per-subject bootstrap (1000 replicates, seed 1234).
- Secondary (reported, outside the rule): HIFI3D with GT-SR and maxabs; FaceScape dev (FR, SR, maxabs; rank-1 with
  expressions); FaceVerse with expressions (FR, SR; rank-1); FaMoS TEST (FR, SR) if the view with operators and the
  scale tables are ready by the end of the trainings, otherwise declared missing; accuracy of s against log S_i of the
  eval views.
- Comparisons: NICP P2Tri, ICP + Chamfer and Chamfer eval with the same GTs, from the E12 csv files
  (`experiments/runs/evidence/e12/methods_spearman.csv`); if the E12 rows can be rebuilt on the same subjects and pairs,
  paired differences on the same replicates.

## Rule (last EMA checkpoint, each seed; the verdict holds if the two seeds agree)

Let g = (rho_model - 0.194) / (0.367 - 0.194) be the fraction of the e108 -> NICP gap closed with GT-FR on HIFI3D.
1. **"reaches NICP"**: rho_model >= 0.289 (lower bound of the NICP CI) and the model CI contains 0.367 or lies above
   it;
2. **"gets close to NICP"**: otherwise, g >= 0.5 (rho >= 0.281) and lower bound of the model CI > 0.194;
3. **"does not get close"**: otherwise.
Secondary: factorized - ctrlfr (same seed) >= +0.03 in both seeds -> "the factorization is needed"; |delta| < 0.03
in both -> "GT and input are enough"; otherwise "unresolved". If the seeds disagree, "discordant" is reported.

## Declared limitations

- Two seeds per C3F arm: the between-seed variability is only roughly estimated.
- Rebuilt C3F store (the store of the 8 October arms no longer exists): the operators of the tar meshes are recomputed,
  eigenvector signs possibly different; all C3F runs of this protocol read the same new store.
- The training noise stays in L0 units (0.05-2 mm), smaller in mm than in arearobust.
- BFM: the original REMESH meshes are similarity-aligned one by one, the BFM size is almost constant.
- FR contains the per-identity robust rigid alignment and the centroid term (d_FR^2 = ||c_i - c_j||^2 + d_F^2): d_F
  does not represent it.

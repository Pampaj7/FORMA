# NoW validation: ranking of the reconstruction methods with NoW and with our metric — rules (written BEFORE the numbers)

Question (declared application of the metric): on the real reconstructions of NoW validation, does our
d_P rank the image-based 3D reconstruction methods as the official NoW benchmark does? Decisions of the authors of 14 October
(phase 2): methods, BFM09 reservation, descriptive role of NoW metrical and of d_F on the image-space methods, MICA out.

Status at the commit of this file:
- **known**: the numbers of `experiments/runs/now_eval` (7 October: official NoW, Chamfer, ICP + Chamfer, joint latent,
  ArcFace on 3DDFA_V2, SynergyNet, PRNet and MICA), including the per-image tau of raw Chamfer (+0.246) and
  ICP + Chamfer (+0.612) on the three methods without MICA;
- **computed but not read for this analysis**: the u of the factorized s1234 / s2345 on the three methods
  (`trainer_v3/ablations/c3f_eval/now/v3factorized{,s2345}e072`, step `now` of `eval_body.sh`), never reported
  (`factorized.md`: "NoW excluded"). Here they are recomputed with the same chain and only the new ones are used;
- **not existing**: reconstructions of 3DDFA-V3 and HRN, NoW metrical on real NoW, d_F on NoW.

## 1. Methods

- **3DDFA_V2, SynergyNet, PRNet**: the existing meshes (352 / 352), runners `experiments/recon/*_run.py`.
- **3DDFA-V3** (Wang et al., CVPR 2024; MIT code, clone `e15385837`; assets from the public model hub
  `Zidu-Wang/3DDFA-V3`, no registration): resnet50 backbone and detector of the demo (retinaface + landmarks). The
  geometry is the chain of `face_model.forward()` up to `v3d`, without the renders (needed only for the images of the
  demo); no line of the clone changed.
- **HRN**: enters only if pytorch3d compiles within 1 h (decision of the authors). The decision is taken on the
  compilation time, before any metric on HRN; if it is out, this is declared.
- **Excluded**: MICA, DECA, EMOCA, SMIRK (FLAME 2020); Pixel3DMM (FLAME 2023 not Open, and preprocessing with MICA);
  Deep3DFaceRecon (BFM09 only with the Basel module).
- **BFM09 reservation**: 3DDFA_V2, 3DDFA-V3 (and HRN) use bases derived from BFM09 redistributed by the authors. Use only
  for research evaluation, with the published inference weights; no reconstructed mesh and no basis is included
  (`README.md` next to this file).
- Images without reconstruction: missing, not imputed. The per-image tau uses the images reconstructed by ALL the
  methods of the set; the counts go into the results.

## 2. Criteria (every reconstruction against the scan of its subject)

- **Original NoW**: official `external/now_evaluation/compute_error.py` (commit `7bd1498`), whole mesh and 7
  landmarks (iBUG 36, 39, 42, 45, 33, 48, 54) as in `now_eval`; score of the image = median of the per-vertex
  distances of the cropped scan (`now_median`).
- **NoW metrical**: the same code with `metrical_eval=True` and `predicted_mesh_unit='mm'` (Procrustes without scale,
  rigid ICP). Meshes in mm:
  - 3DDFA-V3 (and HRN): from the units of the model. Deep3DFaceRecon `util/load_mats.py` divides the BFM09 bases by 1e5
    ("unify the scale to decimeter"): 1 unit = 100 mm. Check BEFORE the numbers: ex-ex distance of the mean shape
    between 80 and 110 mm; if it fails, we stop and report it;
  - 3DDFA_V2, SynergyNet, PRNet (image space): the mesh brought to the size of the T7 template (similarity from
    ITS landmarks, `now_common.to_canonical`). **Descriptive** (decision of the authors): the scale is chosen by the
    protocol, not by the method.
- **d_P (ours, primary)**: factorized **s1234** (replicate **s2345**), `epoch072_ema.pth`, the checkpoints of the
  calibration (`factorized_calibration.csv`). NoW patches at the size of the template, with the chain of `now_eval`
  (`now_prepare_meshes.py`, unit-area operators k_eig 128) and of `eval_body.sh` (`eval_v3.py`, scale tables
  with `unit_source` "patch T7"). d_P = c x dp_per_unit x ||u_rec - u_scan||; c and dp_per_unit are constants and
  change no order.
- **d_F**: sqrt((S_r - S_s)^2 + S_r S_s d_P^2), S = exp(s) (`factorized_v3.form_distance`, d_P calibrated with c).
  On the patches at the size of the template for all methods (S almost constant: descriptive). **Metric d_F** only for
  3DDFA-V3 (and HRN): patches with RIGID alignment to the template (Procrustes without scale on the 7 landmarks), scan and
  reconstruction in mm, same NoW crop; descriptive.
- **Comparators**: raw Chamfer (`chamfer_raw`, `now_geometric.py`) = primary comparator; ICP + Chamfer
  in mm (`icp_chamfer_mm`) = secondary (it is almost the NoW measure: an expected ceiling, not a result).

## 3. Primary statistic

- **Per-image tau**: for every image, Kendall tau-a between the order of the K methods according to d_P and according to
  original NoW (tied pairs = 0); mean over the images.
- **95% CI** percentile, bootstrap per subject: 20 subjects, 1000 replicates, seed 1234; weight of the image = count
  of its subject in the replicate (`now_summarize.concordance`). The same replicates serve all the rows.
- **Delta** = tau(d_P) - tau(raw Chamfer), paired CI on the same replicates.
- Set of methods: all those included in sec. 1. Sensitivity (descriptive): the three methods of 7 October.

## 4. Outcome (per seed; the final outcome is the one shared by s1234 and s2345, otherwise INCONCLUSIVE)

- **INFORMATIVE POSITIVE**: CI of tau(d_P) entirely above 0 **and** CI of the delta not entirely below 0.
- **NEGATIVE**: CI of tau(d_P) entirely below 0, **or** CI of the delta entirely below 0.
- **INCONCLUSIVE**: any other case.

With 4-5 methods and 20 subjects the CIs will be wide. The global ranking has K(K-1)/2 pairs (6 or 10) and stays
descriptive: no verdict on the order of the methods in itself.

## 5. Descriptive (no verdict)

- Yardstick: per-image tau between NoW metrical and original NoW, and between ICP + Chamfer and original NoW.
- Ranking per criterion: mean of the per-image scores (NoW also the median of all the concatenated distances,
  as the benchmark), bootstrap CI, P(first); global tau between the rankings.
- Per-image tau within each challenge (neutral, expressions, occlusions, selfie).
- d_F (template size) and d_P against original NoW and against NoW metrical.
- Metric d_F against NoW metrical where the units are known: Spearman across the images within the method, CI per
  subject; per-image tau only if there are at least two metric methods.
- Spearman within each method between d_P and original NoW.

## 6. MICA

MICA produces the mesh with FLAME 2020, which we do not use: it is removed from every reported result, including those of 7 October.
Note in `experiments/runs/now_eval/NOTE_MICA.md`; the summary of `now_eval` is regenerated on the three methods.

## 7. Outputs

`results.md` and the per-image and per-method csv files in this folder; meshes, patches, operators and embeddings outside the
repository. Every deviation from these rules goes into `results.md`, section "Deviations", with the date.

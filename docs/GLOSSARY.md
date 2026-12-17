# Glossary of non-English identifiers

Python identifiers are kept as written, and some data names (column names, keys, values) could not be renamed without changing the code; their meaning is listed here.

| Identifier | Meaning |
|---|---|
| `"## Lettura" (cd_eval.py)` | reading: marker searched in the existing results.md to preserve the hand-written text, kept |
| `"## Spearman con <GT>, lettura <kind>" and "## Test di invarianza" (cd_eval.py, cd_tex.py)` | Spearman with <GT>, reading <kind> / invariance test: section-header prefixes parsed by cd_tex.py from results.md, kept in the original language (the rest of each header is translated) |
| `"(em. 4, non cal.)"` | "(am. 4, non-cal.)": amendment 4, non-calibrated (method label in the csv) |
| `"(lettura non dichiarata)" / "testa adattata" / "(landmark del rilevatore, lmk_det)"` | (undeclared reading) / fitted head / (detector landmarks, lmk_det): method labels stored in csv files, kept as data |
| `"(patch metrica)"` | (metric patch) (criterion value in within_method.csv) |
| `"75 scansioni delle sequenze B, 252 divisioni"` | value of the insieme column: 75 scans of the B sequences, 252 splits (not translated) |
| `"<label>, d_F non cal."` | <label>, uncal. d_F (method label stored in csv files, kept as data) |
| `"<label>, mm (media dei due versi)"` | <label>, mm (mean of the two directions): plug-in reading label, kept as data |
| `"HIFI3D mesh-pair senza crop"` | "HIFI3D mesh-pair without crop" (column name in curve.md) |
| `"NoW originale - NoW metrical"` | original NoW - metrical NoW (delta type, data value) |
| `"[fail]" / "[ok]"` | worker status (compared) |
| `"con noisy" / "senza noisy"` | with noisy / without noisy (group keys, not translated) |
| `"controllo: C3M e123 su A10, ..."` | check: C3M e123 on A10 (method label) |
| `"differenza 20 - 5"` | difference 20 - 5 (quantity value in csv files, data) |
| `"faceverse_expr (senza flip, ora)" etc.` | evaluation-set keys in normals.json: without/with flip, now/before (not translated) |
| `"ingresso globale ... L0 100 mm"` | "global input ... L0 100 mm" (training log line) |
| `"media dei 4 bersagli" / "media: <method> (<g>)" (d3_e2.py)` | mean of the 4 targets: target labels in d3_e2_delta.csv, kept as data |
| `"non applicabile"` | not applicable (status value in realy_na.json, kept as data) |
| `"nostro (paper)"` | ours (paper) (competitor group label) |
| `"nostro, 4 letture (2 semi x cal./non cal.)"` | ours, 4 readings (2 seeds x cal./not cal.) (label) |
| `"regione GNM" / "regione FLAME" / "Chamfer pura in mm"` | GNM region / FLAME region / pure Chamfer in mm: region and label values in csv files, kept as data |
| `"riferimento: paper s1234" etc.` | reference: ... (model labels in metrics.csv, compared) |
| `"righe non finite" / "mesh fallite" / "ripieghi del detector"` | non-finite rows / failed meshes / detector fallbacks: unresolved reasons written in the non_risolto csv column, kept as data |
| `"senza crop" / "col crop" / "righe col crop" / "all_cross, righe col crop" / "media 15 coppie" / "media crop 5 coppie" / "media 20 senza crop" / "media 5 stessa topologia" / "col crop - senza crop" / "media"` | without crop / with crop / rows with crop / all_cross, rows with crop / mean of 15 pairs / mean of 5 crop pairs / mean of 20 without crop / mean of 5 same topology / with crop - without crop / mean: group, set and quantity values in csv files, kept as data |
| `"senza crop" / "righe col crop" / "con <t>"` | without crop / rows with crop / with <t> (row group labels, data values) |
| `"senza crop, senza noisy" / "con noisy" / "con <t>" / "tutte"` | without crop, without noisy / with noisy / with <t> / all: group values in csv files, kept as data |
| `"si" / "no" / "non risolto" (d3_e2.py readings)` | yes / no / unresolved: values in readings.json, kept as data |
| `"stimati - esatti"` | estimated - exact (delta type, data value) |
| `"tau per immagine, dP" / "delta tau d_P - ..." / "esito (REGOLE sez. 4)"` | tau per image / delta tau / outcome (REGOLE sec. 4) (quantity labels in metrics.csv, compared) |
| `"tutte (json ufficiale)"` | all (official json) (block value in official.csv) |
| `"| metodo" (cd_tex.py)` | method: table-header prefix parsed from results.md, kept |
| `(secondario)` | "(secondary)": marker in the comparison labels, tested with "secondario" in lab to suppress the verdict of secondary comparisons (experiments/point_variants/dgcnn/dg_report.py) |
| `5 varianti senza crop` | "5 no-crop variants": value of the variant column for the cross-discretization bench, used as a key (experiments/invariance_vs_steps/ivs.py) |
| `56_calibration_procedura_letterale` | template of the 56 calibration subjects, literal procedure (json key) |
| `<braccio>` | placeholder: arm (model seed) |
| `<chiave>` | <key> (path placeholder) |
| `<colonna>` | placeholder: column |
| `<distanza>` | <distance> (column-name placeholder) |
| `<dominio>` | placeholder: domain |
| `<evidenza>` | placeholder: the evidence folder (experiments/runs/evidence/ava256_conf) |
| `<insieme>` | placeholder: set |
| `<mesh canoniche>` | <canonical meshes> (CLI placeholder) |
| `<metodo>` | placeholder: method |
| `<modello>` | placeholder: model |
| `<nodo>` | <node> (CLI placeholder) |
| `<passo>` | placeholder: step |
| `<percorso>` | placeholder: path |
| `<regione>` | <region> (path placeholder) |
| `<seme>` | <seed> (path placeholder) |
| `<set>: unificata ricalcolata vs disco, max |diff| dopo /max` | translated in the code (keys of the checks block of gt.json); gt.json files generated before keep the original key |
| `<topologia>` | placeholder: topology |
| `ARM_LABEL / BL_LABEL in zs_summarize.py, ": variante - base"` | arm labels; "variant - base" comparison name (compared against paired.csv and with "variante" in c) |
| `B_LABEL in d3_stats.py ("GNM (visto) vB, mesh d'identita' SR", ...)` | GNM (seen) vB, identity mesh SR: column labels matching bp_paired labels, kept as data |
| `CLABEL in pr_noise.py ("landmark esatti", "rilevatore (insightface 1k3d68 su render)") and the plug-in labels/family built from it` | exact landmarks / detector (...): labels stored in fm_plugin.json and csv files, kept as data |
| `CODICE_CONGELATO` | "frozen code": placeholder that replaces the path of the frozen code copy in the compared launch.txt (experiments/backbone_ablation/test_compact_launch.sh) |
| `DIAGNOSI/ORACOLO` | "DIAGNOSIS/ORACLE": value of LAB, written in the etichetta column of every CSV and in the report headers (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `D_salvate_max_abs` | maximum absolute difference against the saved distances (experiments/fit_standard/std_read.py) |
| `E|registrazioni` | registrations of set E (json key) |
| `FLAME 2023 fit vB, identity mesh (FR sui fit)` | FLAME 2023 fit vB, identity mesh (FR on the fits): method label written by experiments/mm_agreement/ma.py |
| `FORMA avanti / FORMA dietro / pari` | FORMA ahead / FORMA behind / tie (verdict values, compared) |
| `GNM fit vB, identity mesh (FR sui fit)` | GNM fit vB, identity mesh (FR on the fits): method label written by experiments/mm_agreement/ma.py |
| `GT di calibrazione` | README section "Calibration GT" |
| `ICP + Chamfer in mm / NICP su template in mm / NICP per coppia (cs) / NICP per coppia in mm / NICP per coppia, modo cs / ICP + Chamfer (cs)` | baseline labels "ICP + Chamfer in mm" / "NICP on template in mm" / "per-pair NICP (cs)" / "per-pair NICP in mm" / "per-pair NICP, cs mode" / "ICP + Chamfer (cs)": values of the baseline column of factorized_paired.csv, matched by fact_summary.py |
| `IN-DOMAIN / vicino / zero-shot` | contamination labels: in-domain / near / zero-shot (values, compared) |
| `IPD: 63 mm / IPD della media` | "IPD: 63 mm / IPD of the mean": alternative value of unit_source (v3_work/canonical_gt/gt.py) |
| `LABEL (bp_paired*.py) values, e.g. "GNM (visto), coefficienti", "mesh d'identita' FR"` | GNM (seen), coefficients / identity mesh FR: baseline labels written to and read back from paired.csv, kept as data |
| `LABEL / FAMILY in pr_common.py, CLABEL in pr_eval.py (e.g. "NoW originale (Procrustes + ICP con scala)", "protocolli della comunita'")` | protocol labels and family stored in fm_plugin.json and in the csv metodo column, kept as data |
| `LABEL / VARIANT_LABEL / FAMILY values in gp_common.py (e.g. "DINOv2 ViT-S/14 su render", "percettivo su render")` | labels and families written to fm_plugin.json and read by fm_eval.py into the csv files, kept as data |
| `LABEL in ri.py ("NICP per coppia in mm", "NoW metrical (rilevatore)")` | pairwise NICP in mm, NoW metrical (detector) (labels in csv, keys in paper_tables.py) |
| `LODO pearson <domain>, LODO pearson media` | leave-one-domain-out Pearson on the held-out domain / mean over the 3 domains: grandezza values of ridge.csv, read by the report (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `Licenza` | README section "Licence" |
| `Limiti dichiarati` | section "Declared limitations" of rumore_landmark/results.md |
| `MARK (pr_noise.py) "<!-- da qui in giu': scritto a mano, conservato da pr_noise.py results -->"` | from here down: written by hand, preserved by pr_noise.py results; marker searched in the existing results.md, kept |
| `MARK = "<!-- da qui in giu': scritto a mano, conservato da ri.py results -->"` | marker "from here down: written by hand, kept by ri.py results" (searched in results.md, not translated) |
| `P|registrazioni` | registrations of set P (json key) |
| `P|registrazioni_vs_salvate` | registrations of set P against the saved ones (json key) |
| `REF_LABEL "BFM+ICT+GNM (10^5), e108", CHAMFER_LABEL "Chamfer eval" (comp_summarize.py)` | kept unchanged: comparison names built from them seed the bootstrap ("same name -> same seed") |
| `R_dominio_256_vs_frame_json_max_abs` | domain rotation of the 256 template against frame.json, max abs (json key) |
| `Rigid ICP (estimated size della composition)` | Rigid ICP (estimated size of the composition): method key of supp_fill/S6_compmech/results.json |
| `SAME / OTHER labels in ma.py ("mesh d'identita' (FR sui fit)", "taglia stimata + k ICP cs", "NICP per coppia, mm")` | identity mesh (FR on the fits), estimated size + k ICP cs, pairwise NICP, mm (method labels in csv) |
| `S_fit/S_vero mediana` | median S_fit / S_true: grandezza value in shrink.csv, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_fit~S_vero intercetta OLS mm` | OLS intercept of S_fit on S_true, mm: grandezza value in shrink.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_fit~S_vero pendenza OLS` | OLS slope of S_fit on S_true: grandezza value in shrink.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `S_mediana_mm` | median size S in mm (json key) |
| `S_pred/S_vero mediana, S_pred~S_vero pendenza OLS, rapporto RMS dS_pred/dS (coppie)` | median S_pred/S_true, OLS slope S_pred on S_true, RMS ratio dS_pred/dS over the pairs: grandezza values of size.csv and ridge.csv, matched against mm_agreement/size.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `S_vs_ma_fits_max_abs, k1_vs_comp_kcan_1, sostituzione_tutte_vs_osservato_max_abs` | controls.json keys: S vs ma_fits, k = 1 reading vs composition, all terms substituted vs observed (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `Single FR - solo taglia vera` | Single FR minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `TESI` | "claim": braccio value of the row with the overall verdict (experiments/backbone_ablation/bb_delta.py) |
| `ULRSSM plug-in labels in ulr_eval.py ("per coppia, mm", "via template, GT FR", "(non dichiarata)", "corrispondenza densa imparata")` | per pair, mm / via template, GT FR / (undeclared) / learned dense correspondence: labels and family stored in fm_plugin.json and csv files (also matched in conf_collaudo.py), kept as data |
| `Z_non_finiti / Z_mediana_abs` | number of non-finite embeddings / median |dZ| (output keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `[v3] RESUME from ...: epoch N dal batch N, passo N` | "[v3] RESUME from ...: epoch N from batch N, step N": resume line of the trainer, matched by the smoke and resume tests (train_v3.py) |
| `[v3] checkpoint di ripresa: epoca N, batch N, passo N` | "[v3] resume checkpoint: epoch N, batch N, step N": log line checked by slurm/test_resume.sbatch (train_v3.py) |
| `[v3] passo N: ... (x s/passo)` | "[v3] step N: ... (x s/step)": trainer log line parsed by gpu_producer.RateCtl, experiments/gpu_pipeline and tests (v3_work/trainer/train_v3.py) |
| `_qui` | "here": merge suffix for the values recomputed in this script (valore_qui, lo_qui, hi_qui) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `a_muro, sommato (cc_ext.py)` | wall-clock, summed (cost-model keys) |
| `a_muro_10k_s (proiezione del campione / misura salvata)` | wall clock at 10k in s (projection of the sample / saved measurement): json key of cost_e2e_std/results.json |
| `a_muro_s / mesh_a_muro_s / passo1_a_muro_s` | wall-clock seconds: total / of the per-mesh pool / of dn step 1 (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `accordo_forma_vs_mm_agreement` | "FORMA agreement vs mm_agreement": factorized_s1234 d_F cal. against posthoc/mm_agreement (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `accordo_su` | agreement on (experiments/guided_fit/G1_*.json) |
| `aggregate names in ct_eval.py ("trasferiti", "pavimento nativo-autotrasferito", "non visti:<encoder>", "S3 non visti da nessuno") and delta references ("icp: stesso delta", "media dei due same-template")` | transferred / native vs self-transfer floor / unseen by <encoder> / S3 unseen by any / icp: same delta / mean of the two same-template: values in invariance.csv and deltas.csv read by ct_report.py, kept as data |
| `allineamento` | alignment: key of the run fingerprint compared on resume (experiments/guided_fit/gf_opt.py) |
| `alto` | top block of supp:tab:compmech (json key, supp_fill/S6_compmech/results.json) |
| `altri_steps` | other steps: check of the self-test (experiments/guided_fit/G1*_selftest.json) |
| `altro_lam` | other lambda: check of the self-test (experiments/guided_fit/G1*_selftest.json) |
| `altro_modello` | "other model": dummy domain key in the frames-JSON hook test (v3_work/mm/selftest.py) |
| `analisi` | analysis |
| `ancora` | anchor capture (json key) |
| `architettura` | architecture (json key, supp_fill/S47_retrieve_ext) |
| `assente` | missing (csv column) |
| `atomi_mediana, modo` | median atoms, mode (json keys) |
| `ava256-confermativo-calibrazione-2026-10-11:` | hash salt of the split ("ava256-confirmatory-calibration") |
| `avvio` | startup: imports and model loading, timed part before the per-mesh loop (experiments/point_variants/dgcnn/e2e.py) |
| `avvio_s / tabella_scala_s` | seconds of the one-off startup / of writing the scale table (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `basso` | bottom block of supp:tab:compmech (json key, supp_fill/S6_compmech/results.json) |
| `beta_vs_rv_ext_max_abs / fallite_in_rv_ext` | max |diff| of betas vs rv_ext fits / fits failed in rv_ext (famos check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `bordo` | edge |
| `braccio` | arm of an experiment (column / key) |
| `braccio <ref>` | "arm <ref>": baseline label of the dual-rule rows in factorized_paired.csv (fact_paired.py, fact_summary.py) |
| `c_cal_nel_plateau` | c_cal_in_plateau |
| `c_cal_su_oracolo` | c_cal_over_oracle |
| `c_oracolo - sintetico, taglia_vera - sintetico, entrambe - sintetico` | variant minus synthetic: grandezza values of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `c_oracolo, oracolo_al_bordo, c_cal_su_oracolo, c_cal_nel_plateau, calibrata, bordo` | oracle c, oracle at the border, calibrated c over oracle, calibrated c in the plateau, calibrated, border (csv columns and dict keys) |
| `c_per_dominio` | c per domain (key) |
| `c_sintetica, rapporto_c_oracolo_su_sintetica, fattore, fattore_max_spearman, fattore_min_mdae` | synthetic c, oracle c over synthetic c, grid factor, factor at the Spearman maximum, factor at the MdAE minimum: columns of c_oracle.csv / cmax.csv / spearman.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `calcolata` | computed (json key, experiments/runs/evidence/posthoc/capabilities/now_mm/now_mm.py) |
| `calcolato` | computed |
| `calcolo` | "computation": key of the convergence records of the guided-fit runs (experiments/guided_fit/G1_*.json) |
| `campione` | sample (json key, cost_e2e_std/std_summary.py and emb_dim/ed2.py) |
| `canonica` | canonical (reading key) |
| `caricamento_area` | phase: loading plus area computation (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `caso` | chance level (csv column of ed2_probe.csv and json key of ed2_probe.json) |
| `catena_ava_max_abs_Z_congelati` | "chain, Ava, frozen Z": max |Z| of the frozen Ava-256 embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catena_ava_max_abs_dZ` | "chain, Ava": max |dZ| of the sf_embed.py chain against the frozen Ava-256 embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catena_heldout_max_abs_dZ` | "chain, held-out": max |dZ| of the sf_embed.py chain against the existing held-out embeddings (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `catture` | captures (json key, ident_external/ie.py) |
| `celle` | cells |
| `celle_fuori_pool` | cells outside the pool: key of the delta JSON summary (experiments/runs/ablation_loss/abl_eval.py) |
| `celle_open` | printed and recomputed time cells of FORMA-Open (json key, supp_fill/S47_retrieve_ext) |
| `check keys in cc.py (e.g. nan_qui_e_nella_matrice, nan_solo_qui, fallite, render_uguali_a_pr_noise, fallback_uguali, tolleranza_Z, entro_tolleranza, Z_vs_collaudo_L40S, Z_vs_sviluppo_A100, *_convergenti, *_chiamate, bk32_ripieghi_fp64, bk32_guardia_tf32)` | NaN here and in the matrix, NaN only here, failed, renders equal to pr_noise, fallback equal, Z tolerance, within tolerance, Z vs L40S acceptance test, Z vs A100 development, converging, calls, fp64 fallbacks, TF32 guard: json keys, kept |
| `check_Z_vs_matrice` | check of Z against the matrix (json key) |
| `checks keys in dev_fs_summarize.py and zs_arcface_vs_scale.py ("... del breakdown contro ...", "distanze dagli embedding contro ...")` | json keys describing a check: "breakdown GT against matrix", "distances from the embeddings against latent_distance of the pair_metrics" (not translated) |
| `chi` | "who": method column of shares.csv, shrink.csv and predict.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `classe_delta` | class of the delta (equivalent / different / undecided), from bb_delta.verdict (experiments/backbone_ablation/cpu/partA_stats.py) |
| `cloni (folder name)` | clones |
| `codice` | "code": fingerprint key holding the SHA of the code (experiments/guided_fit/gf_opt.py) |
| `colonna` | column (column / key) |
| `colonna, colonna_a, colonna_b` | column, column a, column b (csv columns: method identifiers) |
| `colonna_b` | column b (csv column) |
| `columns of ei.py metrics.csv / deltas.csv (colonna, metodo, famiglia, nostro, metrica, valore, n_scansioni, n_soggetti, n_coppie, n_coppie_stessa_persona, coppie_non_finite, repliche, seme, nostro_etichetta, concorrente, concorrente_etichetta, verso)` | column, method, family, ours, metric, value, number of scans / subjects / pairs / same-person pairs, non-finite pairs, replicates, seed, ours label, competitor, competitor label, direction (values of verso, e.g. "positivo = il nostro meglio" = positive = ours better, kept) |
| `competitors_stessa_quantita` | competitors measuring the same quantity: key (experiments/runs/evidence/posthoc/mm_agreement/controls.json) |
| `con` | with (column of posthoc/famos_size/size.csv: value with size; read by the code) |
| `con noisy` | with noisy (group value; also built at run time as "con {variant}", so it is not renamed) |
| `concorrente` | competitor (column / key) |
| `cond keys in e1_summarize.py ("(a) Delta >= +0.05 e IC > 0", "(b) dev FaceScape stessa direzione", "(c) FaceVerse rank-1 non inferiore (IC > -0.05)", "(d) Delta oltre il pavimento del rumore", "(e) secondo seme C3F s2 - C2F s2 > 0")` | (a) Delta >= +0.05 and CI > 0 / (b) dev FaceScape same direction / (c) FaceVerse rank-1 not inferior / (d) Delta beyond the noise floor / (e) second seed C3F s2 - C2F s2 > 0: dict keys, kept |
| `configurazioni` | configurations (json key, cost_e2e/fit_profile.py) |
| `confronti` | comparisons |
| `confronto` | comparison (value of the righe column in mm_agreement) |
| `confronto, ruolo` | comparison, role (csv columns) |
| `congelato` | frozen (word required in the title of the frozen protocol) |
| `contaminazione` | contamination (column / key) |
| `contro` | against (column) |
| `controlli` | "checks": dictionary of the pre-write checks (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `controlli / controlli_audit / controlli_ok / controlli_eval` | checks / checks of the internal review / checks passed / evaluation checks (keys and file names) |
| `controllo` | check |
| `controllo / valore / atteso` | "check" / "value" / "expected": column names of results_controls.csv (v3_work/trainer/tools/ablation_summary.py) |
| `controllo, valore, atteso` | check, value, expected (csv columns of controls.csv) |
| `controllo_coppie` | pair check: matrices against fact_paired.distances, json key (experiments/point_variants/dgcnn/e2e.py) |
| `controllo_latenti` | check of the latents (json key) |
| `controllo_retrieve_ext` | check against supp:tab:retrieve_ext (json key) |
| `controllo_rv_rv_ava` | check against retrieve_verify and ava_gallery (json key) |
| `copertura` | coverage |
| `copertura_area` | area coverage (key) |
| `coppia` | pair |
| `coppia,totale_cpu,tutti` | row key of sintesi.csv: pair, total CPU, all (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `coppia_isolata.csv, scala_ext.csv` | isolated pair, scale extension (output file names) |
| `coppie` | pairs |
| `coppie_a_muro_s` | wall-clock seconds of the pair phase, json key (experiments/point_variants/dgcnn/e2e.py) |
| `coppie_come` | how the pairs were measured (json key, cost_e2e) |
| `coppie_core_s` | pairs core-seconds, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `coppie_ordered` | ordered pairs (json key) |
| `coppie_s / coppie_come / coppie_ordinate / coppie_thread / coppie_dP` | pairs: seconds / how measured / number of ordered pairs / threads used / number of pairs for d_P (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `cor` | oracle c: reading name in the column names <model>|pred|cor, <model>|vera|cor (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `core_s_mesh / per_mesh_s / mesh_s / fasi_s` | summed per-mesh core-seconds / per-mesh stats / projected per-mesh seconds / per-phase stats (output JSON keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `costante_effettiva` | effective constant (json key) |
| `costante_usata` | constant used (json key) |
| `cpu_fissate` | pinned CPUs, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `crash di prova al passo N` | "test crash at step N": RuntimeError message grepped by the smoke tests (train_v3.py) |
| `cuda_disponibile` | CUDA available, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `dF_cal_ricostruita_vs_form_cal, rho_cal_vs_form_cal_stesse_repliche` | rebuilt calibrated d_F vs form_cal, calibrated rho vs form_cal on the same replicates (keys of controls.json) |
| `dP_gt_vs_gt_sr_max_abs, identita_FR2_rel_max, identita_FR2_rel_mediana, identita_FR2_max_abs, quota_forma_mediana, FR_gt_mediana_mm` | controls.json keys: GT d_P vs gt_sr, FR^2 identity residual (relative max / relative median / absolute max), median shape share, median GT FR in mm (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `dP_unita_u_max_abs / dP_unita_u_max_rel / dP_unita_u_mediana_rif` | d_P in units of u: max abs / max rel deviation / reference median (zdiff keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `dS_vera` | "true dS": gt value of spearman.csv for the per-pair Spearman against |true dS| (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `d_F non cal.` | d_F not calibrated (c = 1); method label kept in fm_eval.METHODS and csv |
| `d_P,fit/d_SR mediana` | per-pair median of d_P,fit / d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py and decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `d_P,fit/d_SR rapporto delle mediane` | ratio of the medians d_P,fit / d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py and decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `d_P,fit/d_SR ratio delle mediane` | d_P of the fit over d_SR, ratio of the medians: row label (posthoc/composition_mech/shrink.csv) |
| `d_P,fit~d_SR pendenza per l'origine` | slope through the origin of d_P,fit on d_SR: grandezza value written by shape_shrink, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `definizioni` | definitions (json key; holds the module docstring or the definitions of the columns) |
| `delta_diverse_stessa, spearman_diverse, spearman_stessa, auc_tutti, rank1_tutti` | delta different - same discretization, Spearman at different / same discretization, AUC / rank-1 over all: metric names in the rows csv (experiments/invariance_vs_steps/ivs.py) |
| `descrizione` | description of the input (csv column, emb_dim/ed2_probe.csv) |
| `dichiarata (v3_work/mm, frame.mm_per_unit)` | "declared (v3_work/mm, frame.mm_per_unit)": unit_source of BFM 2019 in the stream targets (v3_work/stream/targets.py) |
| `diretta / diretta_alpha / composta / k1` | direct reading / direct reading x alpha / composed reading / composition with k = 1: column suffixes such as gnm|diretta in agreement.csv and paired.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `distacco Single FR - <variant>` | gap from Single FR for the variant (positive = FORMA worse): grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `distanza` | distance |
| `distanze_mm_mediana` | median ICP distance in mm (json key, cost_comparison_ext/e2e_synth) |
| `distanze_mm_mediana / distanze_non_finite` | median ICP distance in mm / number of non-finite distances, json keys (experiments/point_variants/dgcnn/e2e.py) |
| `distanze_non_finite` | number of non-finite distances (json key) |
| `distinte` | distinct |
| `diverse / stessa (and diverse_lo, stessa_hi, n_stessa, stessa_media5, ... columns), pooled / celle, media_20_ordinate_senza_crop, media_5_stessa_topologia, senza_crop` | different / same, pooled / cells, mean of 20 ordered without crop, mean of 5 same topology, without crop: csv columns and values in cd_eval.py, kept as data |
| `divisione` | split index of the cross-validation (csv column, emb_dim/ed2_pca_equiv.csv) |
| `dominio` | domain (identifier, csv column) |
| `dominio_R` | domain of the rotation R (key) |
| `dopo` | "after": default --tag of xtemplate.py artifacts (file name artifacts_dopo.json) |
| `dove_coppie_mediana` | pairs at the median of the deviation (experiments/guided_fit/G1_*.json) |
| `dove_deviazione_mediana` | median deviation (experiments/guided_fit/G1_*.json) |
| `dove_n_coppie` | number of pairs (experiments/guided_fit/G1_*.json) |
| `down8k_meno_altre` | down8k minus the others (csv column) |
| `e2e_synth` | default output directory name of the synthetic run (experiments/point_variants/dgcnn/e2e.py) |
| `e_data_finale_vs_vb` | final data term against vB (experiments/guided_fit/G1_*.json) |
| `ed` | not a word: index letters of an np.einsum subscript "kvd,ed->kve" (experiments/guided_fit/gf_opt.py) |
| `equivalente, diverso oltre il margine, non conclusivo` | equivalent, different beyond the margin, inconclusive: per-cell verdict values (experiments/backbone_ablation/bb_delta.py) |
| `equivalenti` | "equivalent" (plural): text in the per_seme csv value "k/n equivalenti" (experiments/backbone_ablation/bb_delta.py) |
| `errore` | error (json key: check not available) |
| `esistente, riga` | existing, row (keys of check tables) |
| `esistente|flame2023|d_P,fit/d_SR rapporto delle mediane` | existing row, FLAME 2023 fit: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esistente|gnm|d_P,fit/d_SR rapporto delle mediane` | existing row, GNM fit: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esistente|icp|d_P,fit/d_SR rapporto delle mediane` | existing row, rigid ICP: ratio of the medians d_P,fit / d_SR (json key, supp_fill/S6_compmech/results.json) |
| `esiti, esito` | outcomes, outcome (variable and csv column); values "confermata" / "non confermata" / "non risolta" / "non calcolata (collaudo)" = confirmed / not confirmed / unresolved / not computed (acceptance test), kept as data (they appear in the shipped rules.csv) |
| `esito` | outcome (csv column) |
| `estrapolazione` | "extrapolation": key of the convergence records (experiments/guided_fit/G1_*.json) |
| `estratte` | "drawn": value of the log_a field in test_loss_arms.json when scales were drawn (experiments/runs/ablation_loss/test_loss_arms.py) |
| `estrazione` | sampling rule (json key) |
| `fa.py` | the fit-audit script experiments/fit_audit/fa.py (file name) |
| `fallite` | failed |
| `fallite_campione` | failed meshes of the sample (json key) |
| `falliti` | failed (experiments/guided_fit/pilot_ids.json) |
| `fcal.py labels (FAMS, BASE, label: "WCCN (u sbiancata), d'", "d_F ricomposta: taglia + u WCCN", "controllo: d_F con u non cal., ...", "nostro <s>, <lab>", "... default (non cal.)", "... configurazione scelta su FaMoS TRAIN (...)"), MARK "<!-- da qui in giu': scritto a mano, conservato da fcal.py eval -->", "verso"` | whitened u / recomposed d_F: size + WCCN u / check: d_F with uncal. u / ours / default (uncal.) / configuration chosen on FaMoS TRAIN: method labels written to metrics.csv and deltas.csv, marker searched in the existing results.md: kept as data |
| `fd.py verdicts ("SUPPORTATA" / "NON SUPPORTATA" / "PARZIALE"), FACTORS labels, LABEL["oracle|cs"], grandezza values ("numeratore (con taglia - senza)", "denominatore (concorrente - nostro)", "f = quota della taglia") and json keys (verdetto, spiega_il_divario, interazioni_AUC, delta_AUC_basso, tagli, scansioni, coppie_stessa_persona, quasi_neutro, soggetti_con_coppie, controllo_metriche_globali_max_abs)` | SUPPORTED / NOT SUPPORTED / PARTIAL, factor labels, oracle size label, numerator (with size - without) / denominator (competitor - ours) / f = share of the size, verdict / explains the gap / AUC interactions / low AUC delta / cuts / scans / same-person pairs / almost neutral / subjects with pairs: values compared in the code or stored in csv and json files, kept |
| `finite_stessa_identita_10_coppie` | finite entries on the same-identity pairs of the 10 variant pairs (json key, supp_fill/S32_xdisc) |
| `fm_eval.py LADDER step labels ("1. togliere la taglia ...", "1b. togliere la taglia per coppia ...", "2. deformazione non rigida per coppia ...", "2b. idem in mm ...", "3. per mesh contro per coppia ...", "4. fit 3DMM vB per mesh ...", "5. nostro ...") and roles principale / secondario` | alignment-ladder comparison labels (confronto column of deltas.csv, read by gt_alignment_sensitivity): 1 remove the size, 1b remove the size per pair, 2 per-pair non-rigid deformation, 2b same in mm, 3 per mesh versus per pair, 4 per-mesh vB 3DMM fit, 5 ours; roles main / secondary; kept |
| `fm_eval.py METHODS labels (metodo column of spearman.csv, e.g. "factorized s1234, d_F non cal.", "NICP su template in mm", "NICP per coppia in mm", "taglia oracolo (S di FR)", "taglia stimata dalla mesh (non oracolo)", "mesh d'identita' FR/SR", "coefficienti", "composizione S_B + k d_P", "GNM (visto)") and families (nostri, geometrici, fit 3DMM, percettivi, spettrali, reti 3D, riferimenti)` | method labels written to the shipped spearman.csv and matched by other scripts: "factorized s1234, non-calibrated d_F", "NICP on template in mm", "per-pair NICP in mm", "oracle size (S of FR)", "size estimated from the mesh (not oracle)", "identity mesh FR/SR", "coefficients", "composition S_B + k d_P", "GNM (seen)"; families ours, geometric, 3DMM fit, perceptual, spectral, 3D networks, references; kept |
| `fm_eval.py T1 labels "righe col crop", "media 20 senza crop", "media 5 stessa topologia", "ICP + Chamfer in mm", "NICP per coppia (cs)", "taglia stimata", "taglia oracolo"` | labels of the earlier T1 csv files compared in the reproduction checks (rows with the crop, mean 20 without crop, mean 5 same topology, per-pair NICP, estimated size, oracle size); kept |
| `fm_eval.py insieme_righe / perturbazione values (nocrop, crop, all_cross, con_perturbazione, coppia_topologie, stessa_topologia, coppia_ordinata, media_20_ordinate_senza_crop, media_5_stessa_topologia, tutte, senza_crop, tutti) and tipo values (vs_nostro, scala_allineamento, migliore_vs_migliore), kind values dichiarata / non dichiarata` | row-set and perturbation values (with perturbation, topology pair, same topology, ordered pair, mean of the 20 ordered without crop, mean of the 5 same topology, all, without crop), delta types (vs ours, alignment ladder, best vs best), declared / undeclared; kept |
| `fonte` | source, as file:line (column / key) |
| `fonte / spostamento_max_vista / tipi / frac_valide / tentativi_medi / size_mask_tutte / s_per_vista / diversi` | "source" / "max view displacement" / "kinds" / "valid fraction" / "mean attempts" / "size_mask all" / "s per view" / "different": keys of the info dicts in the selftest JSON (v3_work/mm_aug/selftest.py) |
| `fonte_famos` | source of the FaMoS time (json key) |
| `fonte_ic_hi` | "source CI high": upper CI bound in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_ic_lo` | "source CI low": lower CI bound in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_max_abs` | "source max abs": max absolute difference against full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_rho` | "source rho": Spearman rho of the same cell in full_matrix/spearman.csv (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `fonte_sintetiche` | source of the time on the synthetic meshes (json key) |
| `fonte_verifica` | source of the verification time (json key) |
| `fonte_viste, riga_producer, fonte_producer` | source of the views, producer log line, source of the producer line (keys) |
| `fonti` | sources |
| `fonti=` | "sources=": stream source preset or domain list, key=value field of the massive.log / node.log start lines (v3_work/stream/slurm/massive.sbatch, massive_node.sh) |
| `forma_vs_paper` | FORMA rows against the paper (json key) |
| `forme_equal` | whether the state_dict shapes are equal (json key) |
| `fr_canonica_vs_supp_mm_mdae` | canonical FR of the fits against supp:tab:mm, MdAE (json key) |
| `fr_vs_blocco_max_abs / comp_vs_blocco_max_abs` | max |diff| of FR / composite, isolated loop vs block computation (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `fr_vs_ma_fits_max_abs / comp_vs_ma_fits_max_abs / mesh_controllate` | max |diff| of FR / composite vs ma_fits.canonical; number of meshes checked (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `fra_i_primi_fotogrammi_E12` | among the first frames of E12 (json key) |
| `fra_le_salvate` | among the saved ones (json key) |
| `fraction_coppie` | fraction of pairs verified (json key part) |
| `frazione_neg, k_x_valore, k_x_lo, k_x_hi` | fraction of negative values, k x value / lower / upper CI bound: csv columns (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `fs_eval.py csv values and columns (tipo values nostro / nostro_k0 / nostro_base / concorrente, contro values migliore / tutte, k_sorpasso values nessuno / braccio value entrambi, columns braccio, contro, famiglia_migliore, rho_nostro, rho_contro, sopra_a_k, stabile_dopo, sd_estrazioni, estrazioni, righe_test_media, soggetti_test, scelta, repliche_non_finite) and MARK "<!-- da qui in giu': scritto a mano, conservato da fs_eval.py results -->"` | ours / ours k0 / non-adapted ours / competitor, best / all, none, both, arm, against, best family, overtaking k, above at k, stable after, sd across draws, draws, mean test rows, test subjects, choice, non-finite replicates: values and columns of the shipped few_shot csv files, kept |
| `geodetiche, "lettura+taglia", "fps+pesi"` | geodesics, read+size, fps+weights: stage names stored in npz files and compared, kept as data |
| `gl` | degrees of freedom (experiments/backbone_ablation/cpu/partA_stats.py) |
| `grandezza` | "quantity": name column of shares.csv, shrink.csv and predict.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `griglia, calibrata, oracolo, bordo` | grid, calibrated, oracle, border (dict keys and csv tipo values) |
| `griglia_nella_banda` | grid values inside the band (json key, k_sensitivity/ks.py) |
| `griglia_nella_banda_tutta_favorevole` | all grid values inside the band favourable (json key) |
| `gw_percettivi` | Gromov-Wasserstein and perceptual metrics |
| `ha.py` | posthoc/human_agreement/ha.py, the analysis of the human-study agreement (module name) |
| `holm_soglia_<seed>, holm_rifiuta_<seed>` | Holm threshold / Holm rejects (csv columns) |
| `ibrido` | hybrid (value of the tipo column of retrieve_verify/metrics.csv: encoder shortlist re-ranked by the verifier) |
| `ic90_lo / ic90_hi` | bounds of the 90% CI (experiments/backbone_ablation/cpu/partA_stats.py) |
| `ic_hi` | upper bound of the 95% confidence interval (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `ic_lo` | lower bound of the 95% confidence interval (CSV column) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `ic_lo, ic_hi` | lower / upper bound of the confidence interval (csv columns) |
| `icp_campione_nocrop_g_axioms` | the same count read from g_axioms.csv (json key, axioms_ext.py) |
| `icp_campione_nocrop_violazioni` | violations of ICP on the sampled nocrop triples (json key, axioms_ext.py) |
| `icp_completo_ricomposto_vs_scala_ext_rel` | relative difference of the recomposed full ICP time against scala_ext (json key) |
| `icp_non_finite_fuori_diagonale` | non-finite off-diagonal ICP entries (json key) |
| `icp_s_per_coppia` | ICP seconds per pair (json key) |
| `identita` | identity |
| `identita'` | identity (argument in pseudo-code) |
| `identita_FR2_max_abs, modello_fr_vs_colonna_max_abs` | maximum gap of the FR^2 identity / of the recomputed model reading (keys) |
| `identita_taglia_e_SR_vere_spearman_fr, accordo_vs_fonti, taglia_vs_fonti, spearman_vs_fonti, problemi` | Spearman FR of the true-size + true-SR identity, agreement / size / Spearman deviations against the sources, failed checks: keys of controls.json (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `ingresso, parametri` | input, parameters (json keys) |
| `insieme` | set, e.g. a subset of rows (column / key) |
| `insieme_righe` | row set (csv column) |
| `intercambiabile, encoder intercambiabile, non dimostrato, non dimostrata` | interchangeable, interchangeable encoder, not shown: per-arm and claim verdict values (experiments/backbone_ablation/bb_delta.py) |
| `intero` | whole (reference value in csv files) |
| `iscrizione` | enrolment |
| `k149_uguale_al_verificatore, k<n>_uguale_a_icp` | "k = whole gallery equals the verifier / ICP": checks.json keys (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `k1_uguale_all_encoder` | "k = 1 equals the encoder": checks.json key (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `k1_uguale_alla_shortlist` | k = 1 equal to the shortlist alone (json key part) |
| `k_canonica_vs_k_json_max_abs, k_can_da_dp_gram_vs_k_json, k_icp_ricalcolato_vs_csv, icp_cs_controllo_vs_fast_npz_max_abs` | controls.json keys: canonical k vs k.json, k_can from the d_P Gram vs k.json, recomputed ICP k vs csv, ICP cs check vs fast.npz (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `k_modello, k_canonica` | k of the model region / k of the canonical region (keys) |
| `keys of fcal.py summary.json and controls (scelte_nostro, scelte_concorrenti, terzili_expr_mm, soggetti, soggetti_tolti, repliche, seme, scansioni, coppie, stessa_persona, repliche_escluse, riferimento, insieme, griglia_*, *_form_ricalcolata_vs_esterna, metriche_di_base_vs_esterna_max_abs)` | choices of ours / of competitors, expr_mm terciles, subjects, removed subjects, replicates, seed, scans, pairs, same person, excluded replicates, reference, set, grid, recomputed form vs external, base metrics vs external: json keys and csv columns, kept |
| `keys of fcal_checks.py output (mediana, quota_sopra_0, disgiunte_meno_NoW_AUC, calib_calib_mediana, riferimento_tutte_le_150, sequenze_disgiunte, bootstrap_calibrazione, ...)` | median, share above 0, disjoint minus NoW AUC, calibration-calibration median, reference on all 150, disjoint sequences, calibration bootstrap: json keys, kept |
| `labels and families in ei.py (OURS / COMPETITORS: "nostro <seed>, d_F non cal.", "NoW metrical (rilevatore)", "ULRSSM faces_xyz per coppia, mm", family "nostro") and MARK "<!-- da qui in giu': scritto a mano, conservato da ei.py eval -->"` | ours <seed>, uncal. d_F / metrical NoW (detector) / per-pair ULRSSM faces_xyz, mm / ours; marker preserved in results.md: values written to the shipped metrics.csv and marker searched in the existing file, kept |
| `latenti_fra_ripetizioni_max_abs` | maximum absolute difference of the latents across repetitions (json key, cost_famos/forma_famos.py) |
| `lettura` | reading (csv column) |
| `li_common.py LABEL ("interazione tardiva, Chamfer su tutti i vertici" / "..., Chamfer sul sottocampione" / "..., OT entropico sul sottocampione") and MODE_LABEL ("ricomposta con S e c' (FR, post hoc)")` | late interaction, Chamfer on all the vertices / on the subsample / entropic OT on the subsample; recomposed with S and c' (FR, post hoc): plug-in labels that end up in the metodo column of the shipped late_interaction/deltas.csv; kept |
| `li_cost.py json keys per_coppia, per_mesh, byte_per_mesh, icp_per_coppia, vettore_per_coppia_N<N>, forward_e_token, sottocampione, vettore` | per pair, per mesh, bytes per mesh, ICP per pair, vector per pair with N meshes, forward and tokens, subsample, vector; kept (keys of costo.json) |
| `li_eval.py "_vettore (d_F cal. / d_P)", " (non dichiarata)", family "interazione tardiva (feature per vertice del nostro encoder)", tipo vs_nostro_vettore, column seme_modello` | vector reference variant (cal. d_F / d_P), "(undeclared)" label suffix, family "late interaction (per-vertex features of our encoder)", delta type vs our vector, model seed; values of pilot_scores.csv and of the plug-in labels (metodo/famiglia of the shipped deltas.csv); kept |
| `lista / n_per_dominio` | "list" (description of the staged mesh list) / meshes per domain (check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `livello` | level (column); per_mesh, per_identita, per_mesh_crop = per mesh, per identity, per mesh with crop |
| `loadavg_fine_misura` | load average at the end of the measurement, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `loadavg_inizio / inizio / loadavg_fine_misura / fine_misura` | load average and timestamp at start / at end of measurement (meta keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py, experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `log-line regexes in e1_summarize.py ("[steps] steps executed:", "dopo N steps", "[steps] N blocchi da")` | patterns matched against the log written by v2_work/fastio/train_steps.py ("[steps] N blocchi da" = N blocks of; "steps executed:") and against stop.txt ("dopo N steps" = after N steps); writer and reader use the same strings |
| `loss_primo_ultimo` | first and last loss (experiments/guided_fit/G1_*.json) |
| `loss_std_ultimi100` | standard deviation of the loss over the last 100 steps (experiments/guided_fit/G1_*.json) |
| `loss_ultimo` | last loss (experiments/guided_fit/G1_*.json) |
| `mappa_allineamento` | "alignment map": phase key (canonical alignment of one mesh) in PHASES and in fasi_s (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `matrice_dev, ava256_descrittivo` | development matrix, Ava-256 descriptive (analysis values) |
| `max_del_p95_mm` | "max of the p95 (mm)": column of gt_on_mesh.csv, maximum over meshes of the per-mesh 95th percentile distance (experiments/pervertex/pv_corr.py) |
| `media` | mean (value of the type column in few_shot/spearman.csv and posthoc/famos_size/size.csv; read by the code) |
| `media_rel_validazione` | mean relative curve on the validation domains (json key, emb_dim/ed2.py) |
| `mediana` | median |
| `mediana / z_mediana` | median / median z |
| `mediana_B1` | median of the bound B' (json key part) |
| `mediana_FR_gt_mm, mediana_diretta_mm, n_coppie_k, n_fallite` | median GT FR in mm, median direct reading in mm, number of pairs used for k, failed ICP pairs: alpha.json keys (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `mediana_della_media_mm` | "median of the mean (mm)": column of gt_on_mesh.csv, median over meshes of the per-mesh mean distance of the true points from the surface (experiments/pervertex/pv_corr.py) |
| `mediana_della_mediana_mm` | "median of the median (mm)": column of gt_on_mesh.csv (experiments/pervertex/pv_corr.py) |
| `mediana_forma` | median of the shape term (json key part) |
| `mediana_rapporto` | median of the ratio |d-FR'|/B' (json key part) |
| `mediana_taglia` | median of the size term (json key part) |
| `mediana_taglia_diff` | median of the size-difference term (json key part) |
| `mesh / coppia / blocco (level values) and tutti (group value) in cc.py` | mesh / pair / block, all: csv values, kept as data |
| `meta_campione` | metadata of the sample (json key) |
| `metodo` | method (column / key) |
| `metodo, dominio, metrica, valore, mediana, sottoinsieme, riferimento, ref_fisso, qui` | method, domain, metric, value, median, subset, reference, fixed reference, here: csv columns / values / json keys, kept |
| `metrica` | metric (column) |
| `metrici` | metric patches (value of the set column in now_ranking) |
| `misura` | measure (column) |
| `mm fr tutte` | mm, FR, all cells (json key part of results_gw.json) |
| `mm sr tutte` | mm, SR, all cells (json key part of results_gw.json) |
| `mm_per_unit_controllo` | "mm_per_unit check": relative deviation of mm_per_unit x factor from the raw FR GT unit (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `modello` | model (column / key; also the "model region" reading key) |
| `motivo` | reason (json key) |
| `multiinsieme_uguale_a_icp_same` | "multiset equal to icp_same": checks.json key (experiments/retrieve_verify/rv_ava.py) |
| `n_campioni` | number of samples (json key, emb_dim/ed2.py) |
| `n_candidati` | number of candidates (experiments/guided_fit/pilot_ids.json, written by gf_g0.py) |
| `n_catture` | number of captures (json key) |
| `n_coppie` | number of pairs (key) |
| `n_fuori_condizione` | number of pairs outside the condition (json key) |
| `n_identita` | number of identities (input column of summary_xdisc.csv, experiments/backbone_ablation/cpu/partA_stats.py) |
| `n_mesh` | number of meshes, json key (experiments/point_variants/dgcnn/e2e.py) |
| `n_mesh_campione` | number of meshes of the sample (json key) |
| `n_righe` | number of rows (csv column) |
| `n_righe_nocrop` | "number of nocrop rows" (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `n_righe_nocrop, n_righe_confronto` | number of nocrop rows, number of comparison rows (keys) |
| `n_soggetti` | number of subjects |
| `n_terne` | number of triples (json key) |
| `n_tre_identita` | number of triples of three identities (csv column, g_axioms_ext.csv) |
| `n_violazioni` | number of violating triples (json key and csv column; capabilities/triangle, todo_20261029b/axioms_ext.py) |
| `non_finite_fuori_diagonale` | non-finite off-diagonal entries (json key part) |
| `non_risolto` | unresolved (outcome flag) |
| `non_sotto_HYB_di_0_01` | not below HYB by 0.01 (experiments/guided_fit/G1*_select*.json) |
| `nostro` | ours |
| `nostro / nostri` | ours (column / method-group label in fm_eval.METHODS) |
| `nostro, contro (breakeven.csv columns)` | ours, against |
| `nostro, nostro_gpu, nostro_bk32 (cc.py)` | ours, ours GPU, ours bk32: method keys written in tempi.csv / sintesi.csv / scala.csv, kept as data |
| `nostro_base` | our non-adapted model (key) |
| `nostro_gpu` | ours on GPU (row name in the cost table) |
| `nota` | note (csv column; free-text values kept as data because they appear in shipped csv files) |
| `note_violazioni` | note on where the violations are (json key) |
| `operatori_cpu_prep` | phase: CPU preparation of the operators (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `operatori_cpu_prep / operatori_cpu` | "CPU operators (preparation)" / "CPU operators": dn phase keys in PHASES and fasi_s (experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `oracolo` | "oracle": model-free prefix of the columns oracolo|vera|solo_taglia and oracolo|vera|SR_vera (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `oracolo_al_bordo` | oracle_at_edge |
| `p_braccio_eq_con_una_cell_al_confine` | probability that an arm is equivalent with one cell at the boundary (experiments/backbone_ablation/seedsim.csv) |
| `p_cell_eq_D0` | probability that a cell is equivalent at D0 (experiments/backbone_ablation/seedsim.csv) |
| `p_cell_eq_al_confine` | probability that a cell is equivalent at the boundary (experiments/backbone_ablation/seedsim.csv) |
| `p_congiunta_D0_corr` | joint probability at D0, correlated cells (experiments/backbone_ablation/seedsim.csv) |
| `p_congiunta_D0_indip` | joint probability at D0, independent cells (experiments/backbone_ablation/seedsim.csv) |
| `parametri` | number of parameters per checkpoint (json key) |
| `pari / non conclusivo / diverso` | tie / inconclusive / different: equivalence verdict values of verdict(), compared in equivalence() (experiments/point_variants/dgcnn/dg_report.py) |
| `pari_al_minimo|<column>` | "ties at the minimum": checks.json key, number of queries whose nearest gallery distance is tied (experiments/retrieve_verify/rv.py, rv_ava.py) |
| `passo` | step (column of the full_matrix / conf_eval csv files; values are data) |
| `passo_iniziale_cache` | initial step of the cache (experiments/guided_fit/G1_*.json) |
| `patch / decimata` | "patch" / "decimated": work_topology value in MMSource.describe() (v3_work/stream/sources.py) |
| `per_coppia_media_ms / per_coppia_mediana_ms` | mean / median time per pair in ms, json keys (experiments/point_variants/dgcnn/e2e.py) |
| `per_coppia_s / proiezione_tutte_le_coppie_10k_core_s` | isolated-pair loop: seconds per pair / projection to all pairs at N = 10^4 in core-seconds (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `per_costruzione` | holds by construction (csv column, boolean) |
| `per_mesh_mediana_ms` | median per-mesh time of each phase in ms, json key (experiments/point_variants/dgcnn/e2e.py) |
| `per_seme, n_semi, primaria, conservata, classe_riferimento` | per seed, number of seeds, primary, conserved, class of the reference: csv columns (experiments/backbone_ablation/bb_delta.py) |
| `percettivi` | perceptual metrics (LPIPS, DINOv2, CLIP, DreamSim) |
| `periodico ogni N passi, rigid_robust` | "periodic every N steps, rigid_robust": alignment value stored in the run fingerprint, compared on resume (experiments/guided_fit/gf_opt.py) |
| `perturbazione` | perturbation (csv column) |
| `phase names in cc.py (caricamento, operatori, scrittura_operatori, tabella_scala, lettura_operatori, operatori_da_cache, indici, confronti, chiamata_1_coppia, procrustes, icp_now, distanza, mappe_e_distanza, totale, totale_cpu, totale_gpu, operatori_gpu, ...)` | loading, operators, operator writing, scale table, operator reading, operators from cache, indices, comparisons, one-pair call, ..., distance, maps and distance, total: phase values in csv files (keyword-argument names), kept |
| `phase names in cc_pure.py (caricamento, cornice, trasferimento, centratura, campionamento)` | loading, frame, transfer, centring, sampling: phase values in csv files, kept |
| `pilota (folder name)` | pilot |
| `piu_allineato` | most aligned: name of an alignment variant (experiments/backbone_ablation/bb_compact.py, experiments/full_matrix/fm_eval.py) |
| `posizione` | position (csv column, pervertex/snap/fig_pervertex_pairs.csv) |
| `pred, vera` | predicted size, true size: size tag inside the column names <model>|pred|..., <model>|vera|... and the taglia column of spearman.csv / agreement.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `predizioni_different` | number of predictions that differ (csv column, emb_dim/ed2_pca_equiv.csv) |
| `problemi` | "problems": list of failed checks (key in controls.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `processi` | number of processes, json key (experiments/point_variants/dgcnn/e2e.py) |
| `proiezione_N1e4` | "projection at N = 10^4": key of timing_<m>.json read for the fit wall-clock projection (experiments/retrieve_verify/rv_ext.py) |
| `proiezione_scala_ext_s` | projected seconds from scala_ext, json key and csv column (experiments/point_variants/dgcnn/e2e.py) |
| `protocolli / nostri / altro` | protocols / ours / other (method family values, data) |
| `provati` | tried (experiments/guided_fit/pilot_ids.json, written by gf_g0.py) |
| `punto` | "point": value of the tipo column of grid_mdae.csv, point estimate at one grid factor (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `qui` | "here": calibration recomputed in this script (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `quota chiusa <variant>` | share of the synthetic gap closed by the variant: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `quota_area` | area share (experiments/guided_fit/G1_*.json) |
| `quota_area_coperta` | covered area share (experiments/guided_fit/G1_*.json) |
| `quota_condizione` | share of pairs that meet the condition (json key, errbound/eb.py) |
| `quota_forma` | share of the shape term (json key part) |
| `quota_insieme` | share of the set (experiments/guided_fit/G1_*.json) |
| `quota_mediana_identita` | median per-identity share (experiments/guided_fit/G1_*.json) |
| `quota_taglia` | share of the size term (json key part) |
| `quota_taglia_diff` | share of the size-difference term (json key part) |
| `quota_tre_identita` | share of triples of three identities (csv column) |
| `quota_varianza_scala` | share of variance due to scale (json key, units_audit/ua.py) |
| `quota_violazioni_con_crop` | share of violating triples with at least one crop (csv column) |
| `quota_violazioni_fra_tre_identita` | share of violating triples among three different identities (csv column) |
| `rapporto` | ratio |
| `rapporto RMS dS_fit / dS` | RMS ratio dS_fit / dS: grandezza value in shrink.csv, read by fig_composition/fc.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `ref_fisso` | fixed reference (reference name) |
| `ref_fisso / ref_a` | fixed reference topology / reference = topology of the query (values) |
| `regione` | region (column / key) |
| `regione_vertici / ciclo_isolato` | number of region vertices per domain / isolated-pair loop block (check keys; experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `registrazione` | "registration": phase key (template ICP + NICP) in PHASES and in the fasi_s output (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `registrazioni_per_query / 149` | "registrations per query / 149": value of the metrica column in metrics.csv, read back as a lookup key (experiments/retrieve_verify/rv.py) |
| `regola` | rule (csv column) |
| `regola_su_factorized_s1234` | "rule on factorized_s1234": check that the pair-selection rule reproduces factorized_s1234 (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `retroproiezione` | backprojection |
| `rho_cal_vs_form_cal_stesse_replicates` | rho of the calibrated reading against form_cal on the same replicates (json key part) |
| `rho_forma, taglia, traslazione` | shape share (rho), size share, translation share of the GT FR^2: grandezza values in shares.csv, read back by tex (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `rho_oracolo` | rho at the oracle c (json key) |
| `rifatte` | recomputed (json key) |
| `riferimento` | reference (column / key) |
| `rifiutato` | "rejected": prefix of the self-test checks, compared by experiments/guided_fit/gf_g1.py (experiments/guided_fit/G1*_selftest.json) |
| `riga` | row |
| `riga, pubblicato, ricalcolato` | row, published, recomputed (keys of the reproduction tables in zs_arcface_vs_scale.py) |
| `righe` | "rows": row-set column/key of agreement.csv (value nocrop) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `righe / riga / n_righe` | rows / row / number of rows |
| `righe_compared` | compared rows (json key) |
| `righe_confrontate, righe_riferimento, righe_nuove_senza_riferimento, n_righe_diversi, n_righe_diverse` | compared rows, reference rows, new rows without reference, number of differing n_rows (keys) |
| `righe_esistenti` | existing rows (json key) |
| `righe_same_variant` | same-variant rows (json key) |
| `righe_same_variant_mask` | same-variant rows inside the mask (json key) |
| `righe_vecchie` | old rows (json key) |
| `ripetizioni` | repetitions (json key) |
| `risultati` | results (json key) |
| `rms_dopo_rigida_regione_mm` | RMS on the region after rigid alignment, mm (json key) |
| `rms_dopo_similarita_regione_mm` | RMS on the region after similarity alignment, mm (json key) |
| `rotazione_rigida_regione_deg` | rotation of the rigid alignment on the region, degrees (json key) |
| `run_esclusi` | excluded runs: key of the delta JSON summary (experiments/runs/ablation_loss/abl_eval.py) |
| `s/passo / steps executed: N (richiesti N) / RESUME from ...: epoch N` | trainer log lines grepped by the smoke: seconds per step / steps executed (requested) / resume from checkpoint at epoch N (experiments/backbone_ablation/smoke_compact.sh) |
| `scala` | scale |
| `scala_allineamento` | scale alignment (delta type) |
| `scarto` | gap |
| `scarto, scarto_semi` | gap / gap between the seeds (columns) |
| `scarto_c` | "c deviation": absolute difference of c from factorized_calibration.csv (key in calib.json) (experiments/runs/evidence/posthoc/single_fr/sf.py) |
| `scarto_pct` | percent deviation of the measurement from the projection, json key and csv column (experiments/point_variants/dgcnn/e2e.py) |
| `scarto_vs_fonte` | difference against the source (json key) |
| `scelto, griglia_bordo, griglia_bordo_max` | chosen lambda, chosen value at the grid boundary: columns of ridge.csv / cmax.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `secondi` | seconds (key) |
| `secondi, riproduzione` | seconds, reproduction (keys of controls.json) |
| `section headers of results.md parsed by ct_tex.py (MD_TAB / MD_SRC: "### Spearman con FR, supporto comune", "### Invarianza (stessa identita' in template diversi), supporto comune", "### Secondaria: patch intera", "Invarianza, patch intera:", "### NoW metrical sulle sue righe", "## 4. Regola di decisione", "### Secondarie post hoc S1 e S3")` | Spearman with FR, common support / invariance (same identity in different templates), common support / secondary: whole patch / invariance, whole patch / metrical NoW on its rows / decision rule / post hoc secondary S1 and S3: prefixes kept in the original language in ct_report.py and ct_tex.py (the rest of each header is translated) |
| `segmento` | "segment": field of the host= lines of node0/node.log matched by the HOST regex (experiments/runs/ablation_loss/cost_probe.py) |
| `seme` | seed (argument name) |
| `seme / semi` | seed / seeds |
| `seme_bootstrap` | bootstrap seed (json key) |
| `seme_replicates` | seed of the replicates (json key) |
| `semi_per_dominio / cpu_seme1_vs_cpu_seme0 / cpu_seme0_vs_gpu` | seed check per domain: CPU seed 1 vs CPU seed 0 / CPU seed 0 vs GPU (output keys; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `sensibilita_N0` | sensitivity to N0 (json key, cost_famos) |
| `sensibilita_icp_composto_cs_simmetrizzata_prima` | sensitivity: composed ICP on cs, symmetrized first (json key, capabilities/triangle/triangle.py) |
| `senza` | without (column of posthoc/famos_size/size.csv: value without size; read by the code) |
| `senza noisy` | without noisy (group value, see "con noisy") |
| `simmetrizzazione` | symmetrization (json key, capabilities/triangle) |
| `sintetico, c_oracolo, taglia_vera, entrambe` | synthetic c with predicted size, oracle c, true size, both oracle c and true size: variant names (VARIANTS keys), used in the grandezza values of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `soggetti` | subjects |
| `soggetti estratti` | drawn subjects (pseudo-code argument) |
| `soglia` | threshold |
| `soglie` | thresholds (experiments/guided_fit/*.json) |
| `solo` | alone (value of the tipo column of retrieve_verify/metrics.csv: encoder or verifier alone) |
| `solo taglia predetta - solo taglia vera` | predicted size only minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `solo_taglia, SR_vera` | "size only" |S_i - S_j|, "true SR": reading names in the column names (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `somma` | "sum": key of stats() output (experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py) |
| `sottoinsieme` | subset (column) |
| `sottoinsiemi_casuali_56` | random subsets of 56 subjects (json key) |
| `spearman_vs_corsa_congelata_max_abs` | Spearman against the frozen run, max abs (json key) |
| `stabilita'` | "stability": value of the famiglia column for the rank-stability rows of per_seed.csv (experiments/backbone_ablation/cpu/partA_stats.py) |
| `stampate` | printed (json key) |
| `stessa` | same (reading of cross_discretization/cost.csv: same variant; read by cd_tex.py) |
| `stessa_lo` | lower CI bound of the same-variant Spearman (json key) |
| `taglia` | size |
| `taglia / prodotto / forma (terms keys)` | size / product of the sizes / shape: keys of the substitution terms in run (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `taglia predetta + SR vera - sintetico` | predicted size + true SR minus synthetic: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `taglia stimata / taglia oracolo / taglia stimata (non oracolo) / oracolo taglia + ICP cs cal. / taglia stimata + ICP cs cal. / taglia stimata + NICP cs cal. / ... (em. 4, non cal.) / e108 (cieco alla taglia)` | "estimated size" / "oracle size" / "estimated size (not oracle)" / "oracle size + calibrated ICP cs" / "estimated size + calibrated ICP cs" / "estimated size + calibrated NICP cs" / "(amendment 4, uncalibrated)" / "e108 (size-blind)": baseline labels in factorized_paired.csv and fact_summary.py |
| `taglia_vera - solo taglia vera` | true size minus true size only: grandezza value of gap.csv (experiments/runs/evidence/posthoc/decomp_diag/dd.py) |
| `tempi.csv, sintesi.csv, scala.csv` | times, summary, scale (output file names) |
| `tempi_s` | times in seconds (json key) |
| `template_256_vs_template_npz_max_abs_mm` | template of the 256 against template.npz, max abs, mm (json key) |
| `tempo` | time (json key) |
| `tensori` | number of tensors per checkpoint (json key) |
| `teste` | heads (argument in pseudo-code) |
| `tetto_rank1_uguale_recall|<column>|k<k>` | "ceiling rank-1 equals recall": checks.json key, max deviation between rank-1 under perfect re-ranking and recall@k (experiments/retrieve_verify/rv.py) |
| `tipo` | type (csv column) |
| `topologia` | topology (argument name) |
| `torch_thread` | torch threads (meta key; experiments/runs/evidence/posthoc/cost_e2e/forma_cpu.py) |
| `training_heldout` | training held-out set (key) |
| `traslazione_fit, traslazione_fit_mm, scarto_diretta_meno_k1_mm` | translation share of the fit FR^2, fit translation in mm, gap direct minus k = 1 in mm: grandezza values in shares.csv (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `traslazione_rel_max` | maximum relative translation (experiments/guided_fit/G1bis_e5check.json) |
| `tutte` | all (row subgroup, data value) |
| `tutte / tutti` | all (values of set / subset columns) |
| `uguale` | equal (json key) |
| `uno_su_k` | one over k (experiments/runs/evidence/posthoc/composition_mech/) |
| `uno_su_k, pendenza_LS_dP_su_dPgt, rapporto_mediana` | 1/k, LS slope through the origin of d_P on GT d_P, median of the per-pair ratio: alpha.json keys, also read by decomp_diag/dd.py (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `v_max_campione` | maximum of v on the sampled triples (csv column) |
| `v_max_violazioni` | maximum of v over the violating triples (json key) |
| `v_mediana_violazioni` | median of v over the violating triples (json key) |
| `v_p99_violazioni` | 99th percentile of v over the violating triples (json key) |
| `valore` | value (column / key) |
| `varianti` | variants |
| `varianti_different` | different variants (json key) |
| `verdict values "PASSA" / "SR SI, FR NO" / "NO" / "NON RISOLTO" (d3_stats.py)` | PASSES / SR YES, FR NO / NO / UNRESOLVED: values in readings.json, kept as data |
| `verifica finta` | "fake check": content of the fake code_snapshot.py written by the test (experiments/backbone_ablation/test_compact_launch.sh) |
| `verifica_s` | verification time in seconds (json key) |
| `verifica_vs_cost_famos_rel` | relative difference of the verification time against cost_famos (json key) |
| `vertici_template_nicp` | NICP template vertices, json key (experiments/runs/evidence/posthoc/cost_e2e/results.md) |
| `viste` | views: column of synthetic.csv naming the view subset of each row (experiments/pervertex/pv_eval.py) |
| `vs_fonti, celle, fonti` | controls.json keys: against the sources, cells, sources (experiments/runs/evidence/posthoc/composition_mech/cm.py) |
| `vs_nostro` | versus ours (delta type) |

Values of `license_vocab` in `training_records/FORMA-Open/views_used.npz`, kept as recorded:

| Value | Meaning |
|---|---|
| `Apache-2.0 (google/GNM, NOTICE)` | GNM Head, Apache-2.0 with its NOTICE |
| `CC-BY-4.0 (FLAME 2023 Open, restrizioni d'uso)` | FLAME 2023 Open, CC BY 4.0 with usage restrictions |
| `MIT (ICT-FaceKit Light, commit da5f95a)` | ICT-FaceKit Light, MIT, at the recorded upstream version |

# Rank stability of the same identity across topologies (DESCRIPTIVE, post hoc)

Code: `experiments/rank_stability/rs.py` (docstring: definitions). For each identity i and pair of topologies (a, b), a != b: Spearman between D[i_a, j_r] and D[i_b, j_r] over the other identities j, overlap of the 5 and of the 10 nearest neighbours, median of |delta rank|. Mean over the pairs for each identity; median over identities [95% bootstrap CI over identities, 1,000 replicates, seed 20261022]. Main reference `ref_fixed` (other identities in the original topology / in the native template); `ref_a` (others in the topology of the query, ordered pairs: same, aggregated, as 'others in b'). Only distances already saved; no GT in the metrics. Paired deltas: median of the differences per identity (FORMA - competitor), same replicates.

## Cross-discretization benchmark (5 variants without crop)

Checks: {"hifi3d": {"same_topology_check_max_dev": {"mm_rigid_icp_chamfer": 0.0, "cs_rigid_icp_chamfer": 0.0, "mm_nicp_p2tri": NaN, "cs_nicp_p2tri": NaN, "plugin:now_original|mm": 0.0}, "gt_fr_stability_min_spearman": 1.0, "coverage_min_identities": {"mm_rigid_icp_chamfer": 100, "cs_rigid_icp_chamfer": 100, "mm_nicp_p2tri": 0, "cs_nicp_p2tri": 0, "plugin:now_original|mm": 100, "plugin:now_metrical|mm": 100, "plugin:realy|mm": 0, "plugin:stirling|mm": 100, "plugin:ulrssm/faces_xyz|pair_fr": 100, "plugin:gw/euclid_128_cgw2|fr": 0, "mm_nicp_template": 100, "plugin:ulrssm/faces_xyz|tpl_fr": 100, "varifold": 100, "gnm_vb_fr": 100, "gnm_vb_comp": 100, "flame2023_vb_fr": 100, "flame2023_vb_comp": 100, "arcface_normals": 100, "plugin:lpips/depth|fr": 100, "plugin:dinov2/depth|fr": 100, "plugin:clip/smooth|fr": 100, "plugin:dreamsim/smooth|fr": 100, "est_cs": 100, "factorized_s1234|form": 100, "factorized_s1234|form_cal": 100, "factorized_s2345|form_cal": 100, "massive_main|form_cal": 100, "massive_open|form_cal": 100, "plugin:ulrssm/faces_xyz|pair_sr": 100, "plugin:gw/euclid_128_cgw2|sr": 0, "plugin:ulrssm/faces_xyz|tpl_sr": 100, "gnm_vb_sr": 100, "flame2023_vb_sr": 100, "plugin:lpips/depth|sr": 100, "plugin:dinov2/depth|sr": 100, "plugin:clip/smooth|sr": 100, "plugin:dreamsim/smooth|sr": 100, "factorized_s1234|shape": 100, "factorized_s2345|shape": 100, "massive_main|shape": 100, "massive_open|shape": 100, "GT FR": 100}, "seconds": 195.97664093971252}, "facescape": {"same_topology_check_max

### hifi3d, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| GNM fit, identity mesh (SR reading) | 0.997 [0.997, 0.998] | 0.940 [0.930, 0.960] | 0.920 [0.880, 0.920] | 1.000 [0.900, 1.000] | 100 |
| GNM fit, size + shape | 0.997 [0.996, 0.997] | 0.935 [0.920, 0.940] | 0.920 [0.880, 0.920] | 1.100 [0.900, 1.200] | 100 |
| GNM fit, identity mesh | 0.995 [0.994, 0.996] | 0.920 [0.900, 0.930] | 0.880 [0.840, 0.920] | 1.200 [0.900, 1.400] | 100 |
| Stirling/ESRC | 0.995 [0.994, 0.995] | 0.930 [0.920, 0.940] | 0.880 [0.880, 0.920] | 1.500 [1.400, 1.500] | 100 |
| FLAME 2023 fit, identity mesh (SR reading) | 0.993 [0.992, 0.994] | 0.900 [0.900, 0.920] | 0.860 [0.840, 0.880] | 1.600 [1.500, 1.800] | 100 |
| FLAME 2023 fit, size + shape | 0.992 [0.990, 0.994] | 0.900 [0.880, 0.920] | 0.860 [0.840, 0.880] | 1.600 [1.400, 1.900] | 100 |
| NoW metrical (rigid) | 0.992 [0.991, 0.993] | 0.920 [0.900, 0.930] | 0.880 [0.860, 0.920] | 1.850 [1.700, 2.000] | 100 |
| NICP to a template, mm | 0.992 [0.990, 0.994] | 0.840 [0.820, 0.860] | 0.780 [0.760, 0.800] | 1.500 [0.900, 2.200] | 100 |
| NoW original (per-pair scale) | 0.990 [0.989, 0.991] | 0.920 [0.900, 0.920] | 0.880 [0.860, 0.880] | 2.000 [1.900, 2.100] | 100 |
| FLAME 2023 fit, identity mesh | 0.989 [0.985, 0.993] | 0.880 [0.860, 0.890] | 0.840 [0.800, 0.840] | 1.750 [1.300, 2.100] | 100 |
| REALY | 0.988 [0.987, 0.989] | 0.883 [0.867, 0.900] | 0.867 [0.833, 0.900] | 2.333 [2.167, 2.500] | 100 |
| Full, d_F calibrated | 0.987 [0.985, 0.990] | 0.860 [0.840, 0.880] | 0.820 [0.800, 0.840] | 2.000 [1.700, 2.400] | 100 |
| Compact, d_F calibrated, seed 1 | 0.987 [0.983, 0.989] | 0.850 [0.830, 0.860] | 0.800 [0.780, 0.840] | 2.100 [1.900, 2.400] | 100 |
| Compact, d_P, seed 2 | 0.986 [0.983, 0.987] | 0.860 [0.850, 0.880] | 0.830 [0.800, 0.840] | 2.500 [2.300, 2.600] | 100 |
| Open, d_F calibrated | 0.985 [0.981, 0.988] | 0.815 [0.790, 0.830] | 0.760 [0.740, 0.800] | 2.150 [1.800, 2.600] | 100 |
| Compact, d_F pre-registered (c=1), seed 1 | 0.982 [0.981, 0.984] | 0.850 [0.830, 0.870] | 0.800 [0.800, 0.840] | 2.700 [2.400, 2.800] | 100 |
| Compact, d_F calibrated, seed 2 | 0.982 [0.979, 0.985] | 0.840 [0.820, 0.860] | 0.800 [0.780, 0.840] | 2.300 [1.900, 2.800] | 100 |
| Compact, d_P, seed 1 | 0.981 [0.978, 0.984] | 0.840 [0.820, 0.850] | 0.790 [0.780, 0.820] | 2.800 [2.400, 3.100] | 100 |
| Full, d_P | 0.981 [0.979, 0.983] | 0.855 [0.840, 0.870] | 0.790 [0.760, 0.800] | 2.900 [2.700, 3.100] | 100 |
| Open, d_P | 0.976 [0.970, 0.979] | 0.800 [0.780, 0.810] | 0.720 [0.700, 0.760] | 3.300 [3.000, 3.600] | 100 |
| LPIPS on depth renders | 0.966 [0.962, 0.971] | 0.810 [0.800, 0.830] | 0.730 [0.700, 0.780] | 3.450 [3.200, 3.800] | 100 |
| Pairwise NICP, size-normalized | 0.962 [0.958, 0.965] | 0.850 [0.833, 0.867] | 0.833 [0.833, 0.833] | 4.083 [3.833, 4.250] | 100 |
| Estimated centroid size | 0.959 [0.952, 0.964] | 0.540 [0.480, 0.600] | 0.340 [0.320, 0.360] | 4.450 [3.500, 5.000] | 100 |
| Pairwise NICP, mm | 0.951 [0.948, 0.954] | 0.817 [0.783, 0.833] | 0.767 [0.767, 0.800] | 4.417 [4.167, 4.667] | 100 |
| Rigid ICP + Chamfer, mm | 0.949 [0.939, 0.953] | 0.800 [0.770, 0.820] | 0.760 [0.720, 0.800] | 5.000 [4.500, 5.500] | 100 |
| ULRSSM, pairwise map (SR reading) | 0.946 [0.940, 0.951] | 0.760 [0.740, 0.780] | 0.700 [0.680, 0.720] | 4.300 [4.000, 4.700] | 100 |
| ULRSSM, pairwise map | 0.938 [0.912, 0.955] | 0.720 [0.700, 0.750] | 0.620 [0.600, 0.640] | 4.400 [3.700, 5.700] | 100 |
| LPIPS on depth renders (SR reading) | 0.930 [0.912, 0.943] | 0.745 [0.720, 0.770] | 0.680 [0.639, 0.700] | 4.500 [4.100, 4.900] | 100 |
| ULRSSM, map to a template (SR reading) | 0.929 [0.915, 0.943] | 0.705 [0.640, 0.740] | 0.580 [0.560, 0.640] | 5.250 [4.598, 6.100] | 100 |
| Rigid ICP + Chamfer, size-normalized | 0.914 [0.901, 0.922] | 0.760 [0.740, 0.800] | 0.730 [0.700, 0.760] | 6.200 [5.400, 7.100] | 100 |
| Varifold, mm | 0.910 [0.896, 0.925] | 0.700 [0.680, 0.720] | 0.620 [0.600, 0.640] | 5.400 [4.000, 5.900] | 100 |
| ULRSSM, map to a template | 0.890 [0.837, 0.920] | 0.610 [0.580, 0.630] | 0.520 [0.500, 0.560] | 6.500 [5.200, 8.200] | 100 |
| ArcFace on normal renders | 0.879 [0.864, 0.886] | 0.710 [0.690, 0.720] | 0.660 [0.620, 0.680] | 7.000 [6.700, 7.500] | 100 |
| DreamSim on shaded renders (SR reading) | 0.772 [0.743, 0.780] | 0.540 [0.510, 0.560] | 0.480 [0.440, 0.500] | 10.500 [10.200, 10.900] | 100 |
| DreamSim on shaded renders | 0.764 [0.745, 0.771] | 0.550 [0.520, 0.570] | 0.480 [0.440, 0.500] | 10.150 [9.700, 10.600] | 100 |
| CLIP on shaded renders (SR reading) | 0.736 [0.719, 0.751] | 0.485 [0.460, 0.510] | 0.400 [0.360, 0.420] | 11.150 [10.800, 11.600] | 100 |
| CLIP on shaded renders | 0.726 [0.707, 0.751] | 0.490 [0.470, 0.500] | 0.420 [0.380, 0.440] | 11.600 [10.900, 12.300] | 100 |
| Gromov-Wasserstein | 0.703 [0.630, 0.818] | 0.333 [0.300, 0.367] | 0.267 [0.233, 0.300] | 9.833 [6.833, 14.167] | 100 |
| DINOv2 on depth renders (SR reading) | 0.646 [0.629, 0.673] | 0.375 [0.360, 0.400] | 0.280 [0.260, 0.300] | 14.250 [13.600, 15.000] | 100 |
| DINOv2 on depth renders | 0.641 [0.622, 0.652] | 0.370 [0.330, 0.390] | 0.260 [0.240, 0.300] | 14.200 [13.700, 14.600] | 100 |
| Gromov-Wasserstein (SR reading) | 0.554 [0.528, 0.577] | 0.333 [0.317, 0.333] | 0.267 [0.233, 0.300] | 15.500 [15.000, 16.500] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: GNM fit, identity mesh (SR reading)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| Compact, d_F calibrated, seed 1 | Rigid ICP + Chamfer, mm | 0.039 [0.034, 0.047] | 0.060 [0.030, 0.080] |
| Compact, d_F calibrated, seed 1 | NoW metrical (rigid) | -0.005 [-0.007, -0.003] | -0.060 [-0.080, -0.040] |
| Compact, d_F calibrated, seed 1 | GNM fit, identity mesh (SR reading) | -0.010 [-0.013, -0.008] | -0.100 [-0.110, -0.080] |
| Compact, d_F calibrated, seed 2 | Rigid ICP + Chamfer, mm | 0.037 [0.032, 0.044] | 0.050 [0.020, 0.070] |
| Compact, d_F calibrated, seed 2 | NoW metrical (rigid) | -0.010 [-0.014, -0.004] | -0.070 [-0.090, -0.060] |
| Compact, d_F calibrated, seed 2 | GNM fit, identity mesh (SR reading) | -0.015 [-0.018, -0.012] | -0.100 [-0.120, -0.090] |
| Full, d_F calibrated | Rigid ICP + Chamfer, mm | 0.043 [0.036, 0.051] | 0.060 [0.040, 0.100] |
| Full, d_F calibrated | NoW metrical (rigid) | -0.004 [-0.005, -0.002] | -0.040 [-0.070, -0.030] |
| Full, d_F calibrated | GNM fit, identity mesh (SR reading) | -0.009 [-0.012, -0.006] | -0.085 [-0.110, -0.070] |
| Open, d_F calibrated | Rigid ICP + Chamfer, mm | 0.033 [0.029, 0.042] | 0.030 [-0.000, 0.050] |
| Open, d_F calibrated | NoW metrical (rigid) | -0.005 [-0.011, -0.003] | -0.090 [-0.110, -0.060] |
| Open, d_F calibrated | GNM fit, identity mesh (SR reading) | -0.012 [-0.017, -0.008] | -0.125 [-0.150, -0.110] |

### facescape, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| GNM fit, identity mesh (SR reading) | 0.995 [0.994, 0.996] | 0.920 [0.910, 0.930] | 0.880 [0.860, 0.920] | 1.300 [1.300, 1.500] | 100 |
| FLAME 2023 fit, identity mesh (SR reading) | 0.990 [0.989, 0.991] | 0.880 [0.870, 0.900] | 0.840 [0.800, 0.860] | 1.900 [1.800, 2.200] | 100 |
| Stirling/ESRC | 0.989 [0.987, 0.989] | 0.910 [0.900, 0.920] | 0.880 [0.860, 0.920] | 2.200 [2.000, 2.300] | 100 |
| GNM fit, size + shape | 0.988 [0.985, 0.990] | 0.880 [0.860, 0.900] | 0.840 [0.800, 0.860] | 2.250 [2.000, 2.600] | 100 |
| REALY | 0.985 [0.984, 0.986] | 0.867 [0.867, 0.883] | 0.833 [0.833, 0.833] | 2.500 [2.333, 2.667] | 100 |
| NoW metrical (rigid) | 0.985 [0.984, 0.986] | 0.890 [0.880, 0.900] | 0.860 [0.840, 0.880] | 2.600 [2.500, 2.700] | 100 |
| NoW original (per-pair scale) | 0.985 [0.983, 0.985] | 0.900 [0.880, 0.900] | 0.860 [0.860, 0.880] | 2.500 [2.300, 2.600] | 100 |
| FLAME 2023 fit, size + shape | 0.981 [0.974, 0.984] | 0.820 [0.800, 0.850] | 0.820 [0.800, 0.840] | 3.000 [2.600, 3.400] | 100 |
| Full, d_P | 0.981 [0.978, 0.983] | 0.820 [0.810, 0.850] | 0.760 [0.740, 0.800] | 2.700 [2.500, 3.000] | 100 |
| GNM fit, identity mesh | 0.974 [0.970, 0.978] | 0.820 [0.800, 0.850] | 0.800 [0.760, 0.840] | 3.300 [2.800, 3.500] | 100 |
| Compact, d_P, seed 2 | 0.972 [0.968, 0.975] | 0.805 [0.780, 0.840] | 0.760 [0.740, 0.780] | 3.300 [3.100, 3.500] | 100 |
| FLAME 2023 fit, identity mesh | 0.963 [0.954, 0.972] | 0.795 [0.760, 0.800] | 0.770 [0.740, 0.800] | 3.750 [3.300, 4.500] | 100 |
| Full, d_F calibrated | 0.961 [0.956, 0.965] | 0.775 [0.750, 0.800] | 0.700 [0.680, 0.720] | 4.200 [3.700, 4.500] | 100 |
| Compact, d_F pre-registered (c=1), seed 1 | 0.956 [0.947, 0.962] | 0.760 [0.740, 0.780] | 0.680 [0.640, 0.700] | 4.300 [4.000, 4.900] | 100 |
| Compact, d_P, seed 1 | 0.952 [0.945, 0.958] | 0.760 [0.740, 0.780] | 0.680 [0.640, 0.700] | 4.400 [4.100, 4.900] | 100 |
| Pairwise NICP, mm | 0.946 [0.941, 0.949] | 0.833 [0.817, 0.850] | 0.800 [0.767, 0.800] | 3.833 [3.667, 3.917] | 100 |
| Pairwise NICP, size-normalized | 0.946 [0.941, 0.948] | 0.817 [0.800, 0.833] | 0.800 [0.767, 0.833] | 4.000 [3.833, 4.167] | 100 |
| NICP to a template, mm | 0.941 [0.925, 0.958] | 0.700 [0.660, 0.720] | 0.600 [0.580, 0.640] | 4.900 [4.000, 6.100] | 100 |
| Compact, d_F calibrated, seed 1 | 0.938 [0.932, 0.944] | 0.710 [0.690, 0.740] | 0.660 [0.640, 0.680] | 5.250 [5.000, 5.600] | 100 |
| Compact, d_F calibrated, seed 2 | 0.935 [0.930, 0.942] | 0.730 [0.700, 0.750] | 0.640 [0.620, 0.660] | 5.400 [4.800, 5.800] | 100 |
| Open, d_P | 0.926 [0.920, 0.931] | 0.715 [0.690, 0.730] | 0.640 [0.620, 0.660] | 5.800 [5.300, 6.000] | 100 |
| LPIPS on depth renders (SR reading) | 0.897 [0.874, 0.924] | 0.700 [0.680, 0.740] | 0.620 [0.600, 0.640] | 6.100 [5.600, 6.800] | 100 |
| LPIPS on depth renders | 0.895 [0.865, 0.912] | 0.680 [0.650, 0.710] | 0.620 [0.580, 0.640] | 6.200 [5.700, 7.400] | 100 |
| Rigid ICP + Chamfer, mm | 0.877 [0.860, 0.891] | 0.720 [0.690, 0.760] | 0.700 [0.680, 0.720] | 7.400 [6.600, 8.100] | 100 |
| Rigid ICP + Chamfer, size-normalized | 0.868 [0.849, 0.881] | 0.715 [0.680, 0.750] | 0.680 [0.660, 0.720] | 7.650 [6.900, 8.300] | 100 |
| Open, d_F calibrated | 0.849 [0.832, 0.866] | 0.620 [0.590, 0.640] | 0.540 [0.500, 0.560] | 8.250 [7.800, 8.700] | 100 |
| ArcFace on normal renders | 0.842 [0.829, 0.856] | 0.700 [0.670, 0.720] | 0.620 [0.580, 0.660] | 7.800 [7.500, 8.100] | 100 |
| Varifold, mm | 0.780 [0.764, 0.798] | 0.625 [0.600, 0.640] | 0.550 [0.540, 0.560] | 8.500 [8.000, 9.002] | 100 |
| ULRSSM, map to a template (SR reading) | 0.739 [0.679, 0.784] | 0.530 [0.500, 0.560] | 0.460 [0.420, 0.500] | 11.100 [9.900, 12.800] | 100 |
| ULRSSM, pairwise map (SR reading) | 0.723 [0.705, 0.739] | 0.540 [0.510, 0.560] | 0.480 [0.460, 0.500] | 11.100 [10.600, 11.500] | 100 |
| ULRSSM, pairwise map | 0.684 [0.648, 0.732] | 0.495 [0.460, 0.520] | 0.420 [0.400, 0.460] | 12.050 [10.900, 12.800] | 100 |
| Estimated centroid size | 0.666 [0.545, 0.750] | 0.260 [0.260, 0.290] | 0.180 [0.180, 0.180] | 11.700 [8.600, 17.000] | 100 |
| CLIP on shaded renders | 0.647 [0.626, 0.669] | 0.410 [0.380, 0.420] | 0.320 [0.280, 0.340] | 13.250 [12.500, 14.100] | 100 |
| CLIP on shaded renders (SR reading) | 0.637 [0.611, 0.673] | 0.400 [0.380, 0.420] | 0.320 [0.280, 0.340] | 14.200 [12.900, 14.500] | 100 |
| ULRSSM, map to a template | 0.622 [0.604, 0.666] | 0.420 [0.400, 0.440] | 0.360 [0.320, 0.380] | 13.500 [12.700, 14.300] | 100 |
| DreamSim on shaded renders | 0.610 [0.575, 0.639] | 0.460 [0.430, 0.470] | 0.380 [0.340, 0.400] | 14.550 [13.900, 15.300] | 100 |
| DreamSim on shaded renders (SR reading) | 0.587 [0.566, 0.619] | 0.450 [0.430, 0.470] | 0.380 [0.360, 0.420] | 15.250 [14.500, 15.700] | 100 |
| DINOv2 on depth renders (SR reading) | 0.559 [0.530, 0.582] | 0.345 [0.320, 0.370] | 0.250 [0.220, 0.320] | 16.150 [15.400, 16.600] | 100 |
| DINOv2 on depth renders | 0.550 [0.515, 0.581] | 0.350 [0.320, 0.370] | 0.260 [0.220, 0.300] | 16.550 [16.200, 17.502] | 100 |
| Gromov-Wasserstein | 0.506 [0.367, 0.592] | 0.267 [0.250, 0.317] | 0.167 [0.133, 0.200] | 17.667 [14.333, 19.500] | 100 |
| Gromov-Wasserstein (SR reading) | 0.420 [0.382, 0.440] | 0.292 [0.267, 0.317] | 0.200 [0.200, 0.233] | 19.583 [19.000, 20.333] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: GNM fit, identity mesh (SR reading)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| Compact, d_F calibrated, seed 1 | Rigid ICP + Chamfer, mm | 0.062 [0.046, 0.071] | 0.010 [-0.040, 0.050] |
| Compact, d_F calibrated, seed 1 | NoW metrical (rigid) | -0.043 [-0.051, -0.037] | -0.150 [-0.190, -0.130] |
| Compact, d_F calibrated, seed 1 | GNM fit, identity mesh (SR reading) | -0.056 [-0.061, -0.053] | -0.195 [-0.220, -0.170] |
| Compact, d_F calibrated, seed 2 | Rigid ICP + Chamfer, mm | 0.056 [0.049, 0.078] | -0.010 [-0.040, 0.040] |
| Compact, d_F calibrated, seed 2 | NoW metrical (rigid) | -0.049 [-0.054, -0.038] | -0.160 [-0.180, -0.140] |
| Compact, d_F calibrated, seed 2 | GNM fit, identity mesh (SR reading) | -0.056 [-0.067, -0.050] | -0.190 [-0.210, -0.160] |
| Full, d_F calibrated | Rigid ICP + Chamfer, mm | 0.080 [0.061, 0.090] | 0.025 [-0.010, 0.080] |
| Full, d_F calibrated | NoW metrical (rigid) | -0.022 [-0.027, -0.018] | -0.110 [-0.140, -0.080] |
| Full, d_F calibrated | GNM fit, identity mesh (SR reading) | -0.034 [-0.037, -0.028] | -0.130 [-0.160, -0.100] |
| Open, d_F calibrated | Rigid ICP + Chamfer, mm | -0.019 [-0.044, 0.000] | -0.110 [-0.140, -0.080] |
| Open, d_F calibrated | NoW metrical (rigid) | -0.134 [-0.150, -0.117] | -0.260 [-0.290, -0.240] |
| Open, d_F calibrated | GNM fit, identity mesh (SR reading) | -0.145 [-0.165, -0.123] | -0.295 [-0.310, -0.270] |

### faceverse, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| NICP to a template, mm | 0.927 [0.908, 0.943] | 0.580 [0.540, 0.620] | 0.460 [0.420, 0.500] | 5.300 [4.800, 6.200] | 100 |
| GNM fit, identity mesh | 0.922 [0.905, 0.931] | 0.630 [0.610, 0.660] | 0.580 [0.520, 0.600] | 5.950 [5.498, 6.702] | 100 |
| GNM fit, size + shape | 0.909 [0.887, 0.921] | 0.635 [0.620, 0.680] | 0.580 [0.540, 0.640] | 6.850 [5.900, 7.300] | 100 |
| GNM fit, identity mesh (SR reading) | 0.892 [0.875, 0.910] | 0.630 [0.590, 0.660] | 0.550 [0.520, 0.600] | 7.100 [6.600, 8.000] | 100 |
| Estimated centroid size | 0.868 [0.815, 0.906] | 0.270 [0.230, 0.320] | 0.140 [0.120, 0.180] | 9.050 [7.285, 10.700] | 100 |
| Compact, d_F calibrated, seed 1 | 0.864 [0.815, 0.878] | 0.600 [0.580, 0.640] | 0.520 [0.480, 0.560] | 8.400 [7.700, 9.300] | 100 |
| Compact, d_F calibrated, seed 2 | 0.863 [0.850, 0.875] | 0.590 [0.570, 0.620] | 0.500 [0.460, 0.540] | 8.050 [7.600, 8.700] | 100 |
| Compact, d_P, seed 2 | 0.856 [0.833, 0.871] | 0.585 [0.560, 0.640] | 0.520 [0.460, 0.560] | 8.650 [8.000, 9.500] | 100 |
| FLAME 2023 fit, size + shape | 0.855 [0.828, 0.866] | 0.585 [0.540, 0.610] | 0.500 [0.440, 0.540] | 9.000 [8.400, 9.500] | 100 |
| Rigid ICP + Chamfer, mm | 0.854 [0.818, 0.866] | 0.600 [0.590, 0.630] | 0.510 [0.480, 0.540] | 8.700 [8.200, 9.300] | 100 |
| FLAME 2023 fit, identity mesh (SR reading) | 0.849 [0.819, 0.880] | 0.550 [0.520, 0.590] | 0.500 [0.460, 0.540] | 8.750 [7.900, 9.800] | 100 |
| FLAME 2023 fit, identity mesh | 0.847 [0.828, 0.883] | 0.550 [0.510, 0.590] | 0.440 [0.360, 0.480] | 8.550 [7.500, 9.300] | 100 |
| Rigid ICP + Chamfer, size-normalized | 0.830 [0.785, 0.851] | 0.560 [0.520, 0.570] | 0.470 [0.440, 0.520] | 9.550 [8.900, 10.300] | 100 |
| NoW metrical (rigid) | 0.829 [0.803, 0.857] | 0.560 [0.540, 0.580] | 0.450 [0.420, 0.500] | 9.500 [8.500, 10.000] | 100 |
| Compact, d_F pre-registered (c=1), seed 1 | 0.829 [0.800, 0.859] | 0.585 [0.540, 0.610] | 0.500 [0.460, 0.520] | 9.200 [8.200, 10.300] | 100 |
| Full, d_P | 0.829 [0.814, 0.838] | 0.570 [0.550, 0.590] | 0.480 [0.440, 0.520] | 9.450 [9.300, 9.800] | 100 |
| Compact, d_P, seed 1 | 0.827 [0.799, 0.853] | 0.570 [0.540, 0.590] | 0.480 [0.460, 0.520] | 9.600 [8.500, 10.400] | 100 |
| Full, d_F calibrated | 0.799 [0.772, 0.814] | 0.540 [0.510, 0.560] | 0.460 [0.400, 0.480] | 10.300 [9.600, 10.600] | 100 |
| NoW original (per-pair scale) | 0.796 [0.762, 0.826] | 0.530 [0.500, 0.560] | 0.440 [0.400, 0.480] | 10.500 [9.500, 11.400] | 100 |
| Open, d_F calibrated | 0.784 [0.757, 0.806] | 0.490 [0.470, 0.520] | 0.410 [0.380, 0.440] | 10.450 [9.800, 11.500] | 100 |
| Pairwise NICP, mm | 0.774 [0.745, 0.805] | 0.533 [0.483, 0.567] | 0.417 [0.367, 0.500] | 11.000 [10.500, 11.667] | 100 |
| Open, d_P | 0.773 [0.744, 0.811] | 0.520 [0.490, 0.540] | 0.420 [0.380, 0.440] | 11.300 [9.900, 11.900] | 100 |
| Pairwise NICP, size-normalized | 0.766 [0.742, 0.791] | 0.517 [0.500, 0.567] | 0.417 [0.367, 0.467] | 11.250 [10.500, 12.167] | 100 |
| Varifold, mm | 0.752 [0.711, 0.772] | 0.470 [0.450, 0.500] | 0.390 [0.340, 0.440] | 11.450 [10.800, 12.500] | 100 |
| Gromov-Wasserstein | 0.731 [0.694, 0.789] | 0.400 [0.367, 0.417] | 0.300 [0.267, 0.333] | 10.917 [9.833, 12.000] | 100 |
| Stirling/ESRC | 0.723 [0.667, 0.754] | 0.415 [0.380, 0.450] | 0.320 [0.280, 0.340] | 12.350 [11.200, 13.700] | 100 |
| ULRSSM, map to a template | 0.714 [0.661, 0.738] | 0.410 [0.380, 0.440] | 0.320 [0.260, 0.340] | 11.500 [10.900, 12.200] | 100 |
| ULRSSM, map to a template (SR reading) | 0.711 [0.684, 0.737] | 0.420 [0.390, 0.450] | 0.310 [0.280, 0.340] | 11.850 [11.300, 12.800] | 100 |
| ArcFace on normal renders | 0.704 [0.681, 0.718] | 0.480 [0.470, 0.510] | 0.400 [0.380, 0.440] | 12.750 [12.400, 13.100] | 100 |
| ULRSSM, pairwise map | 0.653 [0.614, 0.672] | 0.455 [0.420, 0.490] | 0.360 [0.320, 0.400] | 13.100 [12.300, 13.802] | 100 |
| Gromov-Wasserstein (SR reading) | 0.638 [0.553, 0.657] | 0.333 [0.283, 0.350] | 0.233 [0.200, 0.267] | 14.417 [13.500, 15.667] | 100 |
| ULRSSM, pairwise map (SR reading) | 0.624 [0.585, 0.647] | 0.445 [0.400, 0.470] | 0.360 [0.320, 0.380] | 13.750 [13.100, 14.500] | 100 |
| LPIPS on depth renders | 0.608 [0.557, 0.663] | 0.360 [0.320, 0.400] | 0.280 [0.260, 0.300] | 16.100 [14.700, 18.000] | 100 |
| REALY | 0.600 [0.551, 0.679] | 0.400 [0.333, 0.433] | 0.267 [0.233, 0.333] | 15.417 [13.833, 16.333] | 100 |
| LPIPS on depth renders (SR reading) | 0.564 [0.521, 0.609] | 0.335 [0.320, 0.370] | 0.270 [0.240, 0.300] | 18.150 [16.800, 19.000] | 100 |
| CLIP on shaded renders | 0.514 [0.445, 0.556] | 0.250 [0.220, 0.270] | 0.170 [0.140, 0.180] | 17.600 [16.100, 18.500] | 100 |
| CLIP on shaded renders (SR reading) | 0.512 [0.462, 0.571] | 0.260 [0.220, 0.280] | 0.170 [0.140, 0.200] | 17.600 [16.100, 18.500] | 100 |
| DINOv2 on depth renders (SR reading) | 0.465 [0.398, 0.508] | 0.240 [0.220, 0.270] | 0.160 [0.140, 0.180] | 19.600 [18.600, 21.100] | 100 |
| DINOv2 on depth renders | 0.452 [0.409, 0.477] | 0.230 [0.210, 0.270] | 0.160 [0.120, 0.160] | 19.950 [18.600, 20.800] | 100 |
| DreamSim on shaded renders | 0.389 [0.335, 0.423] | 0.240 [0.200, 0.270] | 0.160 [0.120, 0.160] | 19.700 [19.100, 21.100] | 100 |
| DreamSim on shaded renders (SR reading) | 0.388 [0.342, 0.424] | 0.240 [0.200, 0.250] | 0.160 [0.140, 0.180] | 20.150 [18.700, 21.000] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NICP to a template, mm):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| Compact, d_F calibrated, seed 1 | Rigid ICP + Chamfer, mm | 0.006 [-0.008, 0.035] | -0.005 [-0.030, 0.020] |
| Compact, d_F calibrated, seed 1 | NoW metrical (rigid) | 0.018 [0.009, 0.047] | 0.020 [-0.010, 0.040] |
| Compact, d_F calibrated, seed 1 | NICP to a template, mm | -0.063 [-0.092, -0.041] | -0.010 [-0.040, 0.050] |
| Compact, d_F calibrated, seed 2 | Rigid ICP + Chamfer, mm | 0.013 [-0.003, 0.024] | -0.010 [-0.040, 0.030] |
| Compact, d_F calibrated, seed 2 | NoW metrical (rigid) | 0.026 [0.009, 0.038] | 0.035 [0.010, 0.040] |
| Compact, d_F calibrated, seed 2 | NICP to a template, mm | -0.062 [-0.078, -0.039] | -0.020 [-0.040, 0.040] |
| Full, d_F calibrated | Rigid ICP + Chamfer, mm | -0.039 [-0.059, -0.028] | -0.055 [-0.090, -0.040] |
| Full, d_F calibrated | NoW metrical (rigid) | -0.040 [-0.060, -0.016] | -0.020 [-0.050, -0.000] |
| Full, d_F calibrated | NICP to a template, mm | -0.123 [-0.144, -0.101] | -0.045 [-0.110, -0.010] |
| Open, d_F calibrated | Rigid ICP + Chamfer, mm | -0.061 [-0.078, -0.031] | -0.110 [-0.130, -0.080] |
| Open, d_F calibrated | NoW metrical (rigid) | -0.058 [-0.076, -0.041] | -0.070 [-0.100, -0.040] |
| Open, d_F calibrated | NICP to a template, mm | -0.142 [-0.164, -0.114] | -0.095 [-0.130, -0.060] |

### faceverse_neutral, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| Stirling/ESRC | 0.996 [0.996, 0.996] | 0.940 [0.940, 0.960] | 0.920 [0.920, 0.920] | 1.200 [1.100, 1.300] | 100 |
| GNM fit, identity mesh (SR reading) | 0.994 [0.993, 0.995] | 0.920 [0.900, 0.930] | 0.880 [0.860, 0.920] | 1.600 [1.500, 1.700] | 100 |
| NoW metrical (rigid) | 0.993 [0.993, 0.994] | 0.920 [0.920, 0.930] | 0.880 [0.880, 0.920] | 1.700 [1.600, 1.700] | 100 |
| GNM fit, size + shape | 0.993 [0.990, 0.994] | 0.900 [0.890, 0.920] | 0.880 [0.860, 0.920] | 1.750 [1.600, 1.900] | 100 |
| NoW original (per-pair scale) | 0.992 [0.992, 0.993] | 0.900 [0.890, 0.920] | 0.880 [0.880, 0.920] | 1.800 [1.700, 1.800] | 100 |
| REALY | 0.991 [0.991, 0.992] | 0.917 [0.900, 0.917] | 0.900 [0.867, 0.900] | 2.000 [1.833, 2.000] | 100 |
| GNM fit, identity mesh | 0.991 [0.989, 0.993] | 0.900 [0.880, 0.920] | 0.880 [0.840, 0.880] | 1.850 [1.600, 2.200] | 100 |
| FLAME 2023 fit, identity mesh (SR reading) | 0.990 [0.989, 0.992] | 0.890 [0.880, 0.900] | 0.860 [0.840, 0.860] | 2.000 [1.800, 2.200] | 100 |
| NICP to a template, mm | 0.990 [0.988, 0.992] | 0.860 [0.850, 0.880] | 0.840 [0.780, 0.860] | 2.000 [1.600, 2.300] | 100 |
| FLAME 2023 fit, size + shape | 0.987 [0.984, 0.989] | 0.885 [0.860, 0.900] | 0.860 [0.840, 0.880] | 2.300 [2.200, 2.500] | 100 |
| FLAME 2023 fit, identity mesh | 0.985 [0.980, 0.987] | 0.860 [0.830, 0.880] | 0.840 [0.800, 0.860] | 2.750 [2.000, 3.000] | 100 |
| Compact, d_P, seed 2 | 0.981 [0.978, 0.984] | 0.865 [0.860, 0.880] | 0.840 [0.800, 0.840] | 2.800 [2.700, 3.000] | 100 |
| Compact, d_F calibrated, seed 2 | 0.976 [0.971, 0.980] | 0.850 [0.830, 0.860] | 0.800 [0.780, 0.840] | 3.100 [2.900, 3.400] | 100 |
| Compact, d_F calibrated, seed 1 | 0.972 [0.966, 0.975] | 0.850 [0.830, 0.870] | 0.800 [0.780, 0.840] | 3.600 [3.200, 3.700] | 100 |
| Compact, d_F pre-registered (c=1), seed 1 | 0.965 [0.959, 0.968] | 0.840 [0.820, 0.850] | 0.800 [0.760, 0.800] | 3.900 [3.600, 4.200] | 100 |
| Compact, d_P, seed 1 | 0.963 [0.957, 0.965] | 0.830 [0.800, 0.850] | 0.780 [0.760, 0.800] | 4.000 [3.700, 4.300] | 100 |
| Rigid ICP + Chamfer, mm | 0.961 [0.955, 0.964] | 0.825 [0.800, 0.860] | 0.800 [0.780, 0.840] | 4.400 [3.800, 4.800] | 100 |
| LPIPS on depth renders | 0.961 [0.945, 0.965] | 0.800 [0.770, 0.840] | 0.760 [0.720, 0.760] | 3.600 [3.400, 4.200] | 100 |
| Rigid ICP + Chamfer, size-normalized | 0.959 [0.953, 0.963] | 0.810 [0.790, 0.830] | 0.770 [0.740, 0.800] | 4.300 [4.100, 4.800] | 100 |
| LPIPS on depth renders (SR reading) | 0.953 [0.931, 0.961] | 0.790 [0.770, 0.810] | 0.720 [0.700, 0.760] | 3.650 [3.400, 4.800] | 100 |
| Pairwise NICP, size-normalized | 0.929 [0.924, 0.932] | 0.750 [0.717, 0.767] | 0.667 [0.667, 0.733] | 5.667 [5.333, 6.000] | 100 |
| Pairwise NICP, mm | 0.926 [0.920, 0.931] | 0.750 [0.733, 0.767] | 0.667 [0.667, 0.733] | 6.167 [5.667, 6.500] | 100 |
| Full, d_P | 0.917 [0.908, 0.921] | 0.710 [0.700, 0.730] | 0.660 [0.640, 0.680] | 6.300 [6.100, 6.600] | 100 |
| Open, d_P | 0.911 [0.896, 0.925] | 0.680 [0.670, 0.700] | 0.620 [0.580, 0.640] | 6.400 [6.200, 6.900] | 100 |
| Estimated centroid size | 0.910 [0.888, 0.929] | 0.420 [0.370, 0.510] | 0.300 [0.280, 0.300] | 6.700 [5.100, 8.207] | 100 |
| Open, d_F calibrated | 0.890 [0.876, 0.902] | 0.650 [0.630, 0.660] | 0.600 [0.540, 0.620] | 7.400 [7.100, 7.800] | 100 |
| Varifold, mm | 0.874 [0.864, 0.884] | 0.720 [0.720, 0.730] | 0.680 [0.680, 0.680] | 6.200 [5.898, 6.500] | 100 |
| Full, d_F calibrated | 0.855 [0.835, 0.870] | 0.660 [0.620, 0.680] | 0.580 [0.540, 0.600] | 8.100 [7.600, 8.800] | 100 |
| ULRSSM, map to a template (SR reading) | 0.840 [0.822, 0.872] | 0.685 [0.670, 0.710] | 0.620 [0.600, 0.640] | 7.650 [7.000, 8.200] | 100 |
| ArcFace on normal renders | 0.817 [0.799, 0.829] | 0.685 [0.670, 0.700] | 0.640 [0.620, 0.660] | 8.200 [7.800, 8.500] | 100 |
| ULRSSM, map to a template | 0.812 [0.783, 0.831] | 0.650 [0.640, 0.670] | 0.580 [0.560, 0.600] | 8.650 [7.795, 9.200] | 100 |
| Gromov-Wasserstein | 0.796 [0.763, 0.820] | 0.475 [0.450, 0.517] | 0.400 [0.367, 0.433] | 9.750 [9.167, 10.500] | 100 |
| DINOv2 on depth renders (SR reading) | 0.776 [0.751, 0.801] | 0.515 [0.480, 0.540] | 0.420 [0.380, 0.440] | 10.650 [9.900, 11.300] | 100 |
| DINOv2 on depth renders | 0.775 [0.758, 0.789] | 0.500 [0.470, 0.510] | 0.400 [0.380, 0.440] | 10.550 [10.200, 11.100] | 100 |
| ULRSSM, pairwise map | 0.758 [0.742, 0.780] | 0.650 [0.630, 0.680] | 0.600 [0.560, 0.620] | 9.600 [9.100, 10.000] | 100 |
| ULRSSM, pairwise map (SR reading) | 0.751 [0.725, 0.777] | 0.640 [0.600, 0.660] | 0.570 [0.540, 0.620] | 10.050 [9.500, 10.600] | 100 |
| CLIP on shaded renders (SR reading) | 0.711 [0.685, 0.726] | 0.470 [0.450, 0.480] | 0.390 [0.360, 0.400] | 12.250 [11.700, 12.800] | 100 |
| CLIP on shaded renders | 0.699 [0.675, 0.723] | 0.470 [0.450, 0.480] | 0.380 [0.340, 0.420] | 12.750 [11.800, 13.200] | 100 |
| DreamSim on shaded renders | 0.685 [0.667, 0.699] | 0.520 [0.500, 0.540] | 0.440 [0.420, 0.460] | 11.900 [11.400, 12.300] | 100 |
| DreamSim on shaded renders (SR reading) | 0.681 [0.655, 0.695] | 0.520 [0.500, 0.530] | 0.440 [0.420, 0.460] | 12.250 [11.700, 12.800] | 100 |
| Gromov-Wasserstein (SR reading) | 0.646 [0.614, 0.676] | 0.433 [0.400, 0.467] | 0.333 [0.300, 0.367] | 14.083 [13.333, 14.833] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Stirling/ESRC):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| Compact, d_F calibrated, seed 1 | Rigid ICP + Chamfer, mm | 0.007 [0.001, 0.011] | -0.000 [-0.020, 0.030] |
| Compact, d_F calibrated, seed 1 | NoW metrical (rigid) | -0.021 [-0.027, -0.018] | -0.080 [-0.100, -0.050] |
| Compact, d_F calibrated, seed 1 | Stirling/ESRC | -0.024 [-0.030, -0.022] | -0.105 [-0.120, -0.090] |
| Compact, d_F calibrated, seed 2 | Rigid ICP + Chamfer, mm | 0.014 [0.011, 0.019] | 0.020 [-0.010, 0.050] |
| Compact, d_F calibrated, seed 2 | NoW metrical (rigid) | -0.017 [-0.019, -0.013] | -0.065 [-0.100, -0.050] |
| Compact, d_F calibrated, seed 2 | Stirling/ESRC | -0.020 [-0.024, -0.016] | -0.105 [-0.120, -0.090] |
| Full, d_F calibrated | Rigid ICP + Chamfer, mm | -0.105 [-0.124, -0.086] | -0.190 [-0.220, -0.170] |
| Full, d_F calibrated | NoW metrical (rigid) | -0.136 [-0.158, -0.124] | -0.270 [-0.290, -0.240] |
| Full, d_F calibrated | Stirling/ESRC | -0.139 [-0.160, -0.127] | -0.300 [-0.320, -0.280] |
| Open, d_F calibrated | Rigid ICP + Chamfer, mm | -0.070 [-0.090, -0.057] | -0.180 [-0.210, -0.150] |
| Open, d_F calibrated | NoW metrical (rigid) | -0.102 [-0.117, -0.091] | -0.270 [-0.290, -0.240] |
| Open, d_F calibrated | Stirling/ESRC | -0.107 [-0.120, -0.096] | -0.300 [-0.330, -0.290] |

## Cross-template benchmark

Checks: {"hifi3d/common": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 137.1460258960724}, "hifi3d/full": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 96.46036767959595}, "facescape/common": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 110.35615992546082}, "facescape/full": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 79.79845929145813}, "faceverse/common": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 102.61861991882324}, "faceverse/full": {"same_topology_check_max_dev": {"compact_s1234|dF": 0.0, "compact_s2345|dF": 0.0, "full|dF": 0.0, "open|dF": 0.0, "icp": 0.0}, "gt_fr_stability_min_spearman": 1.0, "seconds": 68.97335410118103}}

### hifi3d/common, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| FORMA-Compact s1, d_F cal. | 0.973 [0.965, 0.979] | 0.806 [0.791, 0.820] | 0.727 [0.702, 0.747] | 3.256 [2.822, 3.711] | 100 |
| FORMA-Compact s2, d_P | 0.971 [0.967, 0.975] | 0.817 [0.803, 0.829] | 0.758 [0.742, 0.772] | 3.478 [3.378, 3.756] | 100 |
| FORMA-Compact s2, d_F cal. | 0.970 [0.965, 0.976] | 0.802 [0.781, 0.820] | 0.738 [0.716, 0.756] | 3.467 [2.886, 3.867] | 100 |
| NoW metrical (oracle landmarks) | 0.968 [0.965, 0.970] | 0.836 [0.828, 0.851] | 0.802 [0.787, 0.844] | 3.656 [3.500, 3.844] | 100 |
| FORMA-Compact s1, d_P | 0.966 [0.961, 0.970] | 0.803 [0.791, 0.824] | 0.740 [0.720, 0.751] | 3.778 [3.444, 4.111] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.959 [0.954, 0.962] | 0.816 [0.802, 0.827] | 0.773 [0.756, 0.796] | 4.144 [3.977, 4.533] | 100 |
| FORMA-Open, d_F cal. | 0.953 [0.945, 0.963] | 0.719 [0.704, 0.740] | 0.649 [0.622, 0.671] | 4.233 [3.556, 4.911] | 100 |
| FORMA-Full, d_P | 0.943 [0.939, 0.946] | 0.733 [0.707, 0.749] | 0.669 [0.640, 0.689] | 5.067 [4.860, 5.222] | 100 |
| FORMA-Full, d_F cal. | 0.933 [0.916, 0.946] | 0.678 [0.662, 0.722] | 0.622 [0.600, 0.644] | 5.175 [3.867, 5.933] | 100 |
| FORMA-Open, d_P | 0.932 [0.925, 0.939] | 0.722 [0.707, 0.740] | 0.667 [0.631, 0.683] | 5.456 [5.267, 5.806] | 100 |
| NICP to a template, mm | 0.907 [0.886, 0.929] | 0.531 [0.491, 0.593] | 0.420 [0.369, 0.462] | 6.611 [5.289, 8.444] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.016 [0.013, 0.019] | 0.012 [-0.018, 0.024] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | 0.008 [0.005, 0.011] | -0.027 [-0.051, -0.008] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.014 [0.007, 0.017] | -0.008 [-0.027, 0.016] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | 0.006 [-0.000, 0.011] | -0.040 [-0.060, -0.016] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.021 [-0.039, -0.013] | -0.116 [-0.142, -0.067] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | -0.032 [-0.050, -0.022] | -0.138 [-0.164, -0.104] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.004 [-0.011, 0.004] | -0.070 [-0.107, -0.050] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | -0.011 [-0.020, -0.006] | -0.102 [-0.131, -0.076] |

### hifi3d/common, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.970 [0.966, 0.974] | 0.843 [0.833, 0.850] | 0.800 [0.781, 0.833] | 3.488 [3.190, 3.667] | 100 |
| FORMA-Compact s1, d_F cal. | 0.968 [0.958, 0.972] | 0.785 [0.767, 0.798] | 0.712 [0.693, 0.729] | 3.637 [3.133, 4.167] | 100 |
| FORMA-Compact s1, d_P | 0.959 [0.952, 0.965] | 0.795 [0.771, 0.812] | 0.729 [0.695, 0.748] | 4.113 [3.643, 4.405] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.954 [0.948, 0.961] | 0.798 [0.783, 0.805] | 0.760 [0.729, 0.781] | 4.327 [3.976, 4.667] | 100 |
| NICP to a template, mm | 0.912 [0.887, 0.940] | 0.543 [0.505, 0.600] | 0.443 [0.376, 0.481] | 6.143 [4.702, 7.321] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.012 [0.009, 0.015] | -0.014 [-0.024, 0.005] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | 0.000 [-0.004, 0.003] | -0.053 [-0.067, -0.038] |

### hifi3d/common, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.970 [0.966, 0.974] | 0.843 [0.833, 0.850] | 0.800 [0.781, 0.833] | 3.488 [3.190, 3.667] | 100 |
| FORMA-Compact s2, d_P | 0.964 [0.957, 0.969] | 0.798 [0.781, 0.814] | 0.724 [0.705, 0.738] | 3.863 [3.595, 4.131] | 100 |
| FORMA-Compact s2, d_F cal. | 0.961 [0.954, 0.968] | 0.781 [0.760, 0.790] | 0.714 [0.690, 0.738] | 4.106 [3.179, 4.560] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.954 [0.948, 0.961] | 0.798 [0.783, 0.805] | 0.760 [0.729, 0.781] | 4.327 [3.976, 4.667] | 100 |
| NICP to a template, mm | 0.912 [0.887, 0.940] | 0.543 [0.505, 0.600] | 0.443 [0.376, 0.481] | 6.143 [4.702, 7.321] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.008 [0.004, 0.012] | -0.011 [-0.031, 0.002] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | -0.006 [-0.012, -0.002] | -0.056 [-0.071, -0.050] |

### hifi3d/common, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Full, d_F cal. | 0.965 [0.957, 0.971] | 0.750 [0.725, 0.767] | 0.667 [0.633, 0.683] | 3.667 [3.083, 4.167] | 100 |
| NoW metrical (oracle landmarks) | 0.943 [0.934, 0.950] | 0.775 [0.758, 0.792] | 0.733 [0.700, 0.750] | 5.167 [4.833, 5.500] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.928 [0.917, 0.938] | 0.742 [0.725, 0.750] | 0.700 [0.667, 0.717] | 5.750 [5.333, 6.333] | 100 |
| FORMA-Full, d_P | 0.915 [0.904, 0.923] | 0.696 [0.683, 0.700] | 0.608 [0.583, 0.617] | 6.375 [5.667, 6.750] | 100 |
| NICP to a template, mm | 0.907 [0.883, 0.927] | 0.542 [0.458, 0.617] | 0.408 [0.333, 0.483] | 6.792 [4.667, 7.833] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.028 [0.022, 0.034] | 0.017 [0.008, 0.033] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | 0.014 [0.011, 0.022] | -0.017 [-0.042, 0.000] |

### hifi3d/common, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.964 [0.957, 0.967] | 0.827 [0.814, 0.838] | 0.793 [0.776, 0.810] | 3.893 [3.679, 4.119] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.954 [0.945, 0.957] | 0.795 [0.783, 0.800] | 0.757 [0.733, 0.781] | 4.452 [4.179, 4.845] | 100 |
| FORMA-Open, d_F cal. | 0.950 [0.939, 0.954] | 0.710 [0.693, 0.729] | 0.638 [0.610, 0.667] | 4.565 [4.214, 5.012] | 100 |
| FORMA-Open, d_P | 0.938 [0.932, 0.945] | 0.729 [0.719, 0.740] | 0.657 [0.633, 0.671] | 5.333 [4.964, 5.738] | 100 |
| NICP to a template, mm | 0.933 [0.918, 0.945] | 0.617 [0.555, 0.671] | 0.498 [0.410, 0.548] | 5.685 [4.321, 6.571] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.001 [-0.011, 0.006] | -0.062 [-0.098, -0.052] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | -0.014 [-0.021, -0.003] | -0.102 [-0.129, -0.086] |

### hifi3d/full, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| FORMA-Full, d_F cal. | 0.874 [0.837, 0.900] | 0.520 [0.500, 0.547] | 0.425 [0.386, 0.450] | 7.625 [6.000, 8.679] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.737 [0.710, 0.769] | 0.535 [0.511, 0.554] | 0.471 [0.443, 0.479] | 11.018 [10.321, 11.786] | 100 |
| FORMA-Full, d_P | 0.729 [0.710, 0.745] | 0.458 [0.432, 0.476] | 0.346 [0.321, 0.386] | 11.810 [11.464, 12.107] | 100 |
| NICP to a template, mm | 0.637 [0.505, 0.726] | 0.264 [0.243, 0.296] | 0.192 [0.171, 0.214] | 13.929 [10.714, 16.786] | 100 |
| FORMA-Open, d_F cal. | 0.615 [0.568, 0.640] | 0.307 [0.293, 0.338] | 0.219 [0.186, 0.236] | 15.423 [13.964, 16.464] | 100 |
| FORMA-Compact s2, d_P | 0.582 [0.520, 0.618] | 0.300 [0.286, 0.314] | 0.214 [0.186, 0.236] | 15.357 [14.107, 16.750] | 100 |
| FORMA-Open, d_P | 0.564 [0.528, 0.596] | 0.346 [0.300, 0.368] | 0.250 [0.236, 0.279] | 16.357 [15.464, 16.905] | 100 |
| FORMA-Compact s1, d_P | 0.562 [0.511, 0.604] | 0.305 [0.293, 0.321] | 0.214 [0.193, 0.229] | 15.917 [14.607, 17.250] | 100 |
| FORMA-Compact s1, d_F cal. | 0.534 [0.488, 0.573] | 0.286 [0.257, 0.336] | 0.214 [0.186, 0.229] | 17.536 [15.964, 18.571] | 100 |
| FORMA-Compact s2, d_F cal. | 0.446 [0.413, 0.511] | 0.273 [0.254, 0.289] | 0.204 [0.171, 0.221] | 19.714 [17.929, 20.357] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.193 [-0.249, -0.146] | -0.218 [-0.254, -0.200] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.272 [-0.304, -0.242] | -0.246 [-0.275, -0.229] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.126 [0.064, 0.147] | 0.002 [-0.018, 0.036] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.110 [-0.139, -0.055] | -0.205 [-0.239, -0.186] |

### hifi3d/full, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.921 [0.914, 0.931] | 0.685 [0.670, 0.708] | 0.610 [0.590, 0.630] | 6.025 [5.650, 6.200] | 100 |
| NICP to a template, mm | 0.689 [0.653, 0.738] | 0.375 [0.345, 0.405] | 0.280 [0.260, 0.310] | 12.542 [9.950, 14.001] | 100 |
| FORMA-Compact s1, d_P | 0.592 [0.570, 0.619] | 0.314 [0.300, 0.340] | 0.215 [0.200, 0.240] | 15.250 [14.400, 16.100] | 100 |
| FORMA-Compact s1, d_F cal. | 0.526 [0.495, 0.573] | 0.278 [0.265, 0.305] | 0.170 [0.150, 0.200] | 16.425 [15.400, 17.600] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.386 [-0.421, -0.357] | -0.395 [-0.415, -0.375] |

### hifi3d/full, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.921 [0.914, 0.931] | 0.685 [0.670, 0.708] | 0.610 [0.590, 0.630] | 6.025 [5.650, 6.200] | 100 |
| NICP to a template, mm | 0.689 [0.653, 0.738] | 0.375 [0.345, 0.405] | 0.280 [0.260, 0.310] | 12.542 [9.950, 14.001] | 100 |
| FORMA-Compact s2, d_P | 0.589 [0.548, 0.616] | 0.325 [0.292, 0.340] | 0.230 [0.210, 0.250] | 15.425 [14.400, 16.100] | 100 |
| FORMA-Compact s2, d_F cal. | 0.479 [0.442, 0.497] | 0.237 [0.225, 0.260] | 0.155 [0.140, 0.180] | 17.875 [17.300, 18.700] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.441 [-0.480, -0.414] | -0.425 [-0.450, -0.417] |

### hifi3d/full, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Full, d_F cal. | 0.927 [0.917, 0.943] | 0.617 [0.583, 0.633] | 0.500 [0.467, 0.533] | 5.667 [4.667, 6.167] | 100 |
| FORMA-Full, d_P | 0.844 [0.826, 0.851] | 0.500 [0.483, 0.550] | 0.417 [0.367, 0.433] | 9.417 [8.833, 9.671] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.756 [0.732, 0.784] | 0.450 [0.450, 0.483] | 0.367 [0.333, 0.367] | 11.417 [10.833, 12.167] | 100 |
| NICP to a template, mm | 0.153 [0.113, 0.213] | 0.017 [0.000, 0.067] | 0.000 [0.000, 0.000] | 25.583 [24.333, 26.333] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.153 [0.136, 0.167] | 0.158 [0.133, 0.183] |

### hifi3d/full, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.858 [0.844, 0.878] | 0.595 [0.585, 0.605] | 0.500 [0.490, 0.520] | 8.225 [7.650, 8.651] | 100 |
| FORMA-Open, d_F cal. | 0.578 [0.549, 0.600] | 0.290 [0.260, 0.320] | 0.200 [0.190, 0.220] | 15.250 [14.700, 16.450] | 100 |
| FORMA-Open, d_P | 0.571 [0.552, 0.593] | 0.305 [0.280, 0.320] | 0.210 [0.184, 0.240] | 16.200 [15.600, 16.700] | 100 |
| NICP to a template, mm | 0.403 [0.370, 0.439] | 0.265 [0.245, 0.290] | 0.215 [0.200, 0.230] | 18.625 [17.050, 19.750] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.288 [-0.308, -0.271] | -0.288 [-0.310, -0.270] |

### facescape/common, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| FORMA-Compact s2, d_P | 0.965 [0.962, 0.970] | 0.795 [0.771, 0.814] | 0.721 [0.700, 0.750] | 3.857 [3.611, 4.071] | 100 |
| FORMA-Compact s1, d_P | 0.962 [0.959, 0.967] | 0.795 [0.778, 0.818] | 0.725 [0.686, 0.750] | 3.940 [3.714, 4.143] | 100 |
| FORMA-Compact s1, d_F cal. | 0.959 [0.952, 0.963] | 0.768 [0.736, 0.789] | 0.697 [0.671, 0.728] | 4.377 [4.000, 4.612] | 100 |
| NoW metrical (oracle landmarks) | 0.958 [0.957, 0.961] | 0.814 [0.800, 0.825] | 0.783 [0.750, 0.800] | 4.143 [4.036, 4.250] | 100 |
| FORMA-Compact s2, d_F cal. | 0.956 [0.951, 0.962] | 0.759 [0.736, 0.771] | 0.687 [0.656, 0.717] | 4.286 [4.167, 4.583] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.951 [0.948, 0.953] | 0.789 [0.772, 0.803] | 0.725 [0.714, 0.750] | 4.592 [4.429, 4.714] | 100 |
| FORMA-Open, d_P | 0.932 [0.924, 0.936] | 0.695 [0.664, 0.707] | 0.607 [0.572, 0.636] | 5.786 [5.583, 6.000] | 100 |
| FORMA-Full, d_P | 0.919 [0.910, 0.923] | 0.664 [0.636, 0.679] | 0.572 [0.536, 0.586] | 5.972 [5.643, 6.179] | 100 |
| FORMA-Open, d_F cal. | 0.860 [0.826, 0.887] | 0.591 [0.550, 0.614] | 0.500 [0.453, 0.522] | 8.643 [7.214, 9.694] | 100 |
| FORMA-Full, d_F cal. | 0.837 [0.803, 0.865] | 0.578 [0.558, 0.602] | 0.518 [0.471, 0.536] | 8.982 [7.622, 9.607] | 100 |
| NICP to a template, mm | 0.754 [0.655, 0.828] | 0.484 [0.411, 0.517] | 0.347 [0.293, 0.407] | 10.431 [8.639, 12.724] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.009 [0.005, 0.011] | -0.026 [-0.047, -0.014] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | 0.002 [-0.002, 0.005] | -0.059 [-0.068, -0.036] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.007 [0.003, 0.013] | -0.032 [-0.050, -0.014] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | 0.002 [-0.005, 0.005] | -0.058 [-0.079, -0.032] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.118 [-0.146, -0.080] | -0.200 [-0.221, -0.175] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | -0.124 [-0.149, -0.087] | -0.230 [-0.254, -0.204] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.095 [-0.118, -0.068] | -0.195 [-0.232, -0.171] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | -0.104 [-0.122, -0.075] | -0.223 [-0.250, -0.196] |

### facescape/common, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.970 [0.969, 0.972] | 0.840 [0.829, 0.848] | 0.807 [0.787, 0.813] | 3.460 [3.333, 3.533] | 100 |
| FORMA-Compact s1, d_P | 0.951 [0.945, 0.955] | 0.757 [0.737, 0.773] | 0.659 [0.633, 0.680] | 4.317 [4.033, 4.733] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.948 [0.946, 0.952] | 0.770 [0.757, 0.783] | 0.707 [0.687, 0.727] | 4.598 [4.367, 4.800] | 100 |
| FORMA-Compact s1, d_F cal. | 0.945 [0.942, 0.951] | 0.737 [0.724, 0.750] | 0.661 [0.620, 0.693] | 4.890 [4.429, 5.101] | 100 |
| NICP to a template, mm | 0.715 [0.663, 0.767] | 0.437 [0.402, 0.477] | 0.323 [0.287, 0.353] | 11.383 [10.267, 13.033] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.001 [-0.004, 0.003] | -0.028 [-0.060, -0.017] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | -0.020 [-0.026, -0.017] | -0.098 [-0.110, -0.081] |

### facescape/common, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.970 [0.969, 0.972] | 0.840 [0.829, 0.848] | 0.807 [0.787, 0.813] | 3.460 [3.333, 3.533] | 100 |
| FORMA-Compact s2, d_P | 0.957 [0.951, 0.964] | 0.763 [0.753, 0.777] | 0.693 [0.667, 0.713] | 4.240 [3.967, 4.433] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.948 [0.946, 0.952] | 0.770 [0.757, 0.783] | 0.707 [0.687, 0.727] | 4.598 [4.367, 4.800] | 100 |
| FORMA-Compact s2, d_F cal. | 0.945 [0.939, 0.950] | 0.723 [0.713, 0.740] | 0.667 [0.647, 0.673] | 4.845 [4.600, 5.133] | 100 |
| NICP to a template, mm | 0.715 [0.663, 0.767] | 0.437 [0.402, 0.477] | 0.323 [0.287, 0.353] | 11.383 [10.267, 13.033] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.004 [-0.009, 0.003] | -0.046 [-0.060, -0.033] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | -0.026 [-0.028, -0.018] | -0.101 [-0.124, -0.090] |

### facescape/common, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.954 [0.950, 0.956] | 0.805 [0.790, 0.815] | 0.755 [0.730, 0.770] | 4.500 [4.300, 4.650] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.940 [0.935, 0.943] | 0.750 [0.735, 0.755] | 0.690 [0.660, 0.710] | 5.250 [5.050, 5.550] | 100 |
| FORMA-Full, d_F cal. | 0.919 [0.908, 0.928] | 0.665 [0.650, 0.685] | 0.575 [0.550, 0.590] | 5.800 [5.350, 6.700] | 100 |
| FORMA-Full, d_P | 0.885 [0.876, 0.902] | 0.647 [0.610, 0.670] | 0.530 [0.510, 0.560] | 6.975 [6.400, 7.300] | 100 |
| NICP to a template, mm | 0.800 [0.767, 0.838] | 0.445 [0.385, 0.490] | 0.320 [0.270, 0.370] | 9.575 [8.400, 11.200] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.016 [-0.028, -0.007] | -0.075 [-0.105, -0.065] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | -0.029 [-0.048, -0.019] | -0.125 [-0.145, -0.110] |

### facescape/common, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| NoW metrical (oracle landmarks) | 0.962 [0.959, 0.963] | 0.820 [0.807, 0.826] | 0.772 [0.753, 0.793] | 4.033 [3.867, 4.200] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.950 [0.945, 0.952] | 0.777 [0.760, 0.790] | 0.713 [0.693, 0.727] | 4.667 [4.533, 4.933] | 100 |
| FORMA-Open, d_P | 0.920 [0.914, 0.929] | 0.685 [0.667, 0.700] | 0.590 [0.560, 0.605] | 5.933 [5.500, 6.233] | 100 |
| FORMA-Open, d_F cal. | 0.844 [0.835, 0.860] | 0.590 [0.557, 0.610] | 0.500 [0.460, 0.527] | 8.550 [8.000, 9.233] | 100 |
| NICP to a template, mm | 0.819 [0.792, 0.851] | 0.482 [0.443, 0.530] | 0.367 [0.319, 0.400] | 9.000 [7.833, 10.000] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.102 [-0.114, -0.090] | -0.200 [-0.221, -0.167] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | -0.115 [-0.128, -0.104] | -0.228 [-0.253, -0.203] |

### facescape/full, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.828 [0.816, 0.840] | 0.564 [0.552, 0.586] | 0.479 [0.448, 0.495] | 9.167 [8.810, 9.733] | 100 |
| FORMA-Full, d_F cal. | 0.795 [0.773, 0.811] | 0.473 [0.457, 0.490] | 0.360 [0.324, 0.400] | 10.290 [9.714, 11.000] | 100 |
| FORMA-Full, d_P | 0.766 [0.744, 0.779] | 0.472 [0.452, 0.490] | 0.347 [0.329, 0.371] | 11.238 [10.667, 11.667] | 100 |
| FORMA-Open, d_P | 0.659 [0.621, 0.693] | 0.390 [0.371, 0.420] | 0.281 [0.257, 0.314] | 14.333 [13.238, 14.800] | 100 |
| FORMA-Open, d_F cal. | 0.630 [0.596, 0.686] | 0.420 [0.395, 0.450] | 0.373 [0.352, 0.400] | 13.667 [12.000, 14.571] | 100 |
| NICP to a template, mm | 0.628 [0.523, 0.696] | 0.476 [0.453, 0.486] | 0.448 [0.419, 0.457] | 11.186 [9.139, 13.381] | 100 |
| FORMA-Compact s1, d_P | 0.622 [0.592, 0.651] | 0.368 [0.333, 0.395] | 0.240 [0.229, 0.257] | 14.714 [13.952, 15.190] | 100 |
| FORMA-Compact s1, d_F cal. | 0.620 [0.568, 0.666] | 0.364 [0.329, 0.381] | 0.257 [0.229, 0.280] | 14.756 [12.905, 15.733] | 100 |
| FORMA-Compact s2, d_F cal. | 0.604 [0.560, 0.641] | 0.379 [0.357, 0.407] | 0.287 [0.257, 0.314] | 14.024 [12.810, 15.133] | 100 |
| FORMA-Compact s2, d_P | 0.578 [0.547, 0.596] | 0.339 [0.310, 0.348] | 0.229 [0.210, 0.276] | 15.393 [14.867, 16.333] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.200 [-0.242, -0.150] | -0.202 [-0.227, -0.171] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.223 [-0.266, -0.167] | -0.193 [-0.219, -0.143] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.038 [-0.059, -0.023] | -0.081 [-0.133, -0.062] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.214 [-0.253, -0.145] | -0.133 [-0.167, -0.104] |

### facescape/full, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.873 [0.868, 0.879] | 0.620 [0.600, 0.650] | 0.518 [0.500, 0.550] | 7.450 [7.250, 7.675] | 100 |
| FORMA-Compact s1, d_P | 0.545 [0.527, 0.579] | 0.315 [0.285, 0.330] | 0.210 [0.183, 0.233] | 15.662 [15.075, 16.375] | 100 |
| FORMA-Compact s1, d_F cal. | 0.470 [0.441, 0.503] | 0.250 [0.225, 0.275] | 0.150 [0.133, 0.180] | 17.421 [16.275, 17.725] | 100 |
| NICP to a template, mm | 0.256 [0.205, 0.275] | 0.159 [0.125, 0.192] | 0.100 [0.080, 0.117] | 20.962 [20.300, 22.175] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.384 [-0.423, -0.352] | -0.366 [-0.375, -0.355] |

### facescape/full, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.873 [0.868, 0.879] | 0.620 [0.600, 0.650] | 0.518 [0.500, 0.550] | 7.450 [7.250, 7.675] | 100 |
| FORMA-Compact s2, d_P | 0.528 [0.505, 0.544] | 0.295 [0.267, 0.310] | 0.200 [0.180, 0.230] | 16.550 [15.750, 16.938] | 100 |
| FORMA-Compact s2, d_F cal. | 0.419 [0.384, 0.434] | 0.204 [0.181, 0.233] | 0.135 [0.120, 0.150] | 18.067 [17.450, 18.750] | 100 |
| NICP to a template, mm | 0.256 [0.205, 0.275] | 0.159 [0.125, 0.192] | 0.100 [0.080, 0.117] | 20.962 [20.300, 22.175] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.452 [-0.474, -0.432] | -0.410 [-0.425, -0.400] |

### facescape/full, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Full, d_P | 0.849 [0.836, 0.859] | 0.529 [0.508, 0.550] | 0.421 [0.400, 0.450] | 8.542 [8.083, 9.188] | 100 |
| FORMA-Full, d_F cal. | 0.845 [0.832, 0.862] | 0.529 [0.508, 0.558] | 0.425 [0.383, 0.450] | 8.542 [8.250, 9.167] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.768 [0.754, 0.777] | 0.508 [0.492, 0.525] | 0.406 [0.383, 0.450] | 10.667 [10.250, 11.000] | 100 |
| NICP to a template, mm | 0.147 [0.110, 0.184] | 0.133 [0.117, 0.150] | 0.100 [0.083, 0.117] | 23.583 [22.417, 24.750] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.072 [0.048, 0.082] | 0.017 [-0.008, 0.050] |

### facescape/full, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.796 [0.789, 0.809] | 0.535 [0.515, 0.550] | 0.430 [0.410, 0.456] | 10.100 [9.600, 10.450] | 100 |
| FORMA-Open, d_P | 0.563 [0.542, 0.582] | 0.302 [0.285, 0.320] | 0.210 [0.190, 0.220] | 16.600 [15.950, 17.050] | 100 |
| FORMA-Open, d_F cal. | 0.409 [0.387, 0.445] | 0.222 [0.205, 0.245] | 0.151 [0.140, 0.170] | 19.225 [18.450, 20.000] | 100 |
| NICP to a template, mm | 0.168 [0.133, 0.200] | 0.122 [0.105, 0.130] | 0.080 [0.070, 0.100] | 23.500 [22.200, 24.600] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.379 [-0.415, -0.353] | -0.295 [-0.315, -0.275] |

### faceverse/common, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| FORMA-Compact s1, d_P | 0.968 [0.963, 0.972] | 0.807 [0.786, 0.824] | 0.771 [0.743, 0.786] | 3.875 [3.571, 4.143] | 100 |
| FORMA-Compact s2, d_P | 0.966 [0.960, 0.969] | 0.824 [0.793, 0.838] | 0.755 [0.729, 0.789] | 4.024 [3.750, 4.214] | 100 |
| FORMA-Compact s1, d_F cal. | 0.954 [0.949, 0.964] | 0.791 [0.764, 0.814] | 0.728 [0.700, 0.764] | 4.387 [4.111, 4.929] | 100 |
| FORMA-Open, d_P | 0.950 [0.940, 0.956] | 0.776 [0.746, 0.790] | 0.707 [0.679, 0.729] | 4.810 [4.571, 5.143] | 100 |
| FORMA-Full, d_P | 0.948 [0.943, 0.952] | 0.766 [0.754, 0.782] | 0.714 [0.679, 0.743] | 5.062 [4.714, 5.238] | 100 |
| FORMA-Compact s2, d_F cal. | 0.946 [0.933, 0.952] | 0.786 [0.764, 0.796] | 0.718 [0.693, 0.739] | 5.018 [4.361, 5.500] | 100 |
| FORMA-Open, d_F cal. | 0.944 [0.938, 0.952] | 0.771 [0.757, 0.789] | 0.711 [0.667, 0.733] | 4.899 [4.571, 5.286] | 100 |
| NoW metrical (oracle landmarks) | 0.942 [0.937, 0.949] | 0.772 [0.754, 0.789] | 0.750 [0.721, 0.771] | 5.000 [4.810, 5.194] | 100 |
| FORMA-Full, d_F cal. | 0.928 [0.904, 0.941] | 0.729 [0.700, 0.750] | 0.661 [0.636, 0.695] | 5.625 [5.178, 6.292] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.928 [0.920, 0.934] | 0.738 [0.725, 0.752] | 0.707 [0.679, 0.736] | 5.732 [5.570, 5.964] | 100 |
| NICP to a template, mm | 0.878 [0.858, 0.895] | 0.579 [0.543, 0.596] | 0.469 [0.429, 0.493] | 7.268 [6.464, 8.036] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.024 [0.017, 0.030] | 0.040 [0.011, 0.068] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | 0.011 [0.005, 0.017] | 0.010 [-0.014, 0.043] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.019 [0.006, 0.027] | 0.043 [0.014, 0.064] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | 0.007 [-0.006, 0.014] | 0.006 [-0.011, 0.025] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.004 [-0.020, 0.013] | -0.016 [-0.038, -0.004] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | -0.013 [-0.034, -0.002] | -0.051 [-0.076, -0.036] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.013 [0.003, 0.022] | 0.036 [0.000, 0.061] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | 0.000 [-0.012, 0.009] | -0.005 [-0.029, 0.014] |

### faceverse/common, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Compact s1, d_P | 0.964 [0.960, 0.971] | 0.812 [0.790, 0.837] | 0.770 [0.740, 0.790] | 3.750 [3.400, 4.000] | 100 |
| FORMA-Compact s1, d_F cal. | 0.950 [0.938, 0.956] | 0.775 [0.760, 0.793] | 0.705 [0.680, 0.727] | 4.767 [4.249, 5.183] | 100 |
| NoW metrical (oracle landmarks) | 0.940 [0.935, 0.944] | 0.777 [0.770, 0.787] | 0.738 [0.720, 0.760] | 4.992 [4.833, 5.117] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.924 [0.920, 0.929] | 0.750 [0.735, 0.757] | 0.700 [0.680, 0.710] | 5.640 [5.467, 5.850] | 100 |
| NICP to a template, mm | 0.888 [0.860, 0.913] | 0.574 [0.535, 0.610] | 0.460 [0.420, 0.500] | 6.858 [5.567, 8.267] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.020 [0.013, 0.032] | 0.016 [-0.000, 0.033] |
| FORMA-Compact s1, d_F cal. | NoW metrical (oracle landmarks) | 0.005 [-0.002, 0.016] | -0.004 [-0.020, 0.010] |

### faceverse/common, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Compact s2, d_P | 0.966 [0.958, 0.970] | 0.810 [0.793, 0.825] | 0.760 [0.740, 0.770] | 3.842 [3.475, 4.100] | 100 |
| FORMA-Compact s2, d_F cal. | 0.941 [0.930, 0.948] | 0.773 [0.750, 0.790] | 0.697 [0.673, 0.720] | 4.838 [4.550, 5.400] | 100 |
| NoW metrical (oracle landmarks) | 0.940 [0.935, 0.944] | 0.777 [0.770, 0.787] | 0.738 [0.720, 0.760] | 4.992 [4.833, 5.117] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.924 [0.920, 0.929] | 0.750 [0.735, 0.757] | 0.700 [0.680, 0.710] | 5.640 [5.467, 5.850] | 100 |
| NICP to a template, mm | 0.888 [0.860, 0.913] | 0.574 [0.535, 0.610] | 0.460 [0.420, 0.500] | 6.858 [5.567, 8.267] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.016 [0.002, 0.029] | 0.024 [-0.007, 0.040] |
| FORMA-Compact s2, d_F cal. | NoW metrical (oracle landmarks) | 0.001 [-0.009, 0.012] | -0.015 [-0.027, 0.013] |

### faceverse/common, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Full, d_P | 0.943 [0.935, 0.947] | 0.748 [0.735, 0.765] | 0.680 [0.660, 0.710] | 5.225 [5.025, 5.525] | 100 |
| FORMA-Full, d_F cal. | 0.938 [0.929, 0.947] | 0.732 [0.710, 0.755] | 0.670 [0.650, 0.700] | 5.312 [4.899, 5.725] | 100 |
| NoW metrical (oracle landmarks) | 0.930 [0.924, 0.934] | 0.760 [0.745, 0.765] | 0.700 [0.690, 0.720] | 5.550 [5.450, 5.700] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.915 [0.910, 0.919] | 0.725 [0.715, 0.735] | 0.660 [0.640, 0.680] | 6.287 [6.025, 6.475] | 100 |
| NICP to a template, mm | 0.901 [0.879, 0.914] | 0.590 [0.555, 0.620] | 0.445 [0.420, 0.510] | 6.450 [5.450, 7.725] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.023 [0.013, 0.029] | 0.007 [-0.025, 0.030] |
| FORMA-Full, d_F cal. | NoW metrical (oracle landmarks) | 0.009 [-0.001, 0.014] | -0.025 [-0.045, -0.005] |

### faceverse/common, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Open, d_P | 0.950 [0.943, 0.955] | 0.765 [0.753, 0.786] | 0.737 [0.713, 0.750] | 4.850 [4.567, 5.233] | 100 |
| FORMA-Open, d_F cal. | 0.950 [0.943, 0.955] | 0.777 [0.758, 0.790] | 0.727 [0.707, 0.747] | 4.750 [4.514, 5.067] | 100 |
| NoW metrical (oracle landmarks) | 0.935 [0.931, 0.940] | 0.767 [0.757, 0.773] | 0.720 [0.700, 0.740] | 5.383 [5.167, 5.533] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.922 [0.917, 0.926] | 0.738 [0.730, 0.747] | 0.680 [0.660, 0.700] | 6.017 [5.805, 6.217] | 100 |
| NICP to a template, mm | 0.899 [0.877, 0.916] | 0.607 [0.563, 0.633] | 0.469 [0.447, 0.493] | 6.867 [5.717, 7.501] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: NoW metrical (oracle landmarks)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.026 [0.013, 0.031] | 0.035 [0.020, 0.053] |
| FORMA-Open, d_F cal. | NoW metrical (oracle landmarks) | 0.012 [0.001, 0.016] | 0.008 [-0.003, 0.023] |

### faceverse/full, tutte (ref_fixed)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| GT FR (control) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100 |
| FORMA-Full, d_P | 0.792 [0.780, 0.805] | 0.530 [0.500, 0.547] | 0.420 [0.400, 0.440] | 10.633 [10.267, 11.000] | 100 |
| FORMA-Full, d_F cal. | 0.772 [0.745, 0.805] | 0.508 [0.493, 0.527] | 0.417 [0.387, 0.440] | 10.933 [10.467, 11.400] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.762 [0.742, 0.787] | 0.530 [0.510, 0.540] | 0.427 [0.413, 0.467] | 11.400 [10.400, 11.600] | 100 |
| FORMA-Compact s1, d_P | 0.746 [0.723, 0.757] | 0.473 [0.447, 0.500] | 0.360 [0.333, 0.387] | 11.800 [11.200, 12.500] | 100 |
| FORMA-Compact s1, d_F cal. | 0.724 [0.698, 0.757] | 0.443 [0.420, 0.473] | 0.343 [0.307, 0.373] | 12.300 [11.533, 13.002] | 100 |
| FORMA-Compact s2, d_P | 0.715 [0.688, 0.735] | 0.440 [0.407, 0.460] | 0.360 [0.307, 0.387] | 13.183 [12.267, 13.467] | 100 |
| FORMA-Compact s2, d_F cal. | 0.703 [0.673, 0.723] | 0.407 [0.393, 0.447] | 0.293 [0.267, 0.320] | 12.467 [11.600, 13.000] | 100 |
| FORMA-Open, d_P | 0.671 [0.636, 0.694] | 0.403 [0.373, 0.427] | 0.293 [0.267, 0.320] | 14.000 [13.400, 14.467] | 100 |
| FORMA-Open, d_F cal. | 0.573 [0.560, 0.634] | 0.347 [0.313, 0.367] | 0.247 [0.227, 0.267] | 15.417 [14.667, 16.400] | 100 |
| NICP to a template, mm | 0.561 [0.512, 0.703] | 0.350 [0.313, 0.393] | 0.257 [0.240, 0.280] | 14.183 [10.800, 16.600] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.028 [-0.076, -0.000] | -0.088 [-0.107, -0.060] |
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.056 [-0.073, -0.021] | -0.112 [-0.140, -0.093] |
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.027 [-0.007, 0.037] | -0.017 [-0.047, 0.013] |
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.177 [-0.206, -0.144] | -0.172 [-0.200, -0.140] |

### faceverse/full, unseen:compact_s1234 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Compact s1, d_P | 0.787 [0.761, 0.804] | 0.521 [0.500, 0.550] | 0.400 [0.383, 0.433] | 10.271 [9.167, 10.708] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.773 [0.761, 0.793] | 0.575 [0.542, 0.592] | 0.500 [0.467, 0.533] | 10.396 [9.750, 10.625] | 100 |
| FORMA-Compact s1, d_F cal. | 0.755 [0.714, 0.785] | 0.483 [0.442, 0.500] | 0.400 [0.333, 0.417] | 11.188 [10.333, 11.833] | 100 |
| NICP to a template, mm | 0.452 [0.354, 0.516] | 0.221 [0.183, 0.250] | 0.133 [0.133, 0.167] | 18.375 [15.792, 20.125] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s1, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.043 [-0.067, -0.012] | -0.092 [-0.117, -0.067] |

### faceverse/full, unseen:compact_s2345 (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.773 [0.761, 0.793] | 0.575 [0.542, 0.592] | 0.500 [0.467, 0.533] | 10.396 [9.750, 10.625] | 100 |
| FORMA-Compact s2, d_P | 0.719 [0.693, 0.748] | 0.467 [0.442, 0.492] | 0.367 [0.333, 0.400] | 12.000 [11.042, 12.542] | 100 |
| FORMA-Compact s2, d_F cal. | 0.671 [0.633, 0.711] | 0.412 [0.392, 0.458] | 0.333 [0.300, 0.367] | 12.854 [11.833, 13.667] | 100 |
| NICP to a template, mm | 0.452 [0.354, 0.516] | 0.221 [0.183, 0.250] | 0.133 [0.133, 0.167] | 18.375 [15.792, 20.125] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Compact s2, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.108 [-0.130, -0.071] | -0.150 [-0.167, -0.117] |

### faceverse/full, unseen:full (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| FORMA-Full, d_P | 0.757 [0.749, 0.768] | 0.500 [0.475, 0.525] | 0.417 [0.400, 0.450] | 11.604 [11.292, 11.833] | 100 |
| FORMA-Full, d_F cal. | 0.740 [0.693, 0.765] | 0.450 [0.433, 0.467] | 0.367 [0.350, 0.383] | 12.354 [11.667, 13.292] | 100 |
| Rigid ICP + Chamfer, mm (symmetric) | 0.646 [0.622, 0.670] | 0.442 [0.425, 0.458] | 0.350 [0.333, 0.367] | 14.146 [13.167, 14.792] | 100 |
| NICP to a template, mm | 0.178 [0.104, 0.226] | 0.125 [0.075, 0.142] | 0.067 [0.033, 0.067] | 24.167 [22.500, 26.583] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Full, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | 0.071 [0.041, 0.099] | 0.017 [-0.025, 0.050] |

### faceverse/full, unseen:open (ref_a)

| method | Spearman | overlap@10 | overlap@5 | median |delta rank| | identities |
|---|---|---|---|---|---|
| Rigid ICP + Chamfer, mm (symmetric) | 0.716 [0.691, 0.737] | 0.515 [0.490, 0.530] | 0.430 [0.400, 0.450] | 11.762 [11.350, 12.125] | 100 |
| FORMA-Open, d_P | 0.624 [0.579, 0.650] | 0.383 [0.375, 0.395] | 0.280 [0.260, 0.300] | 14.113 [13.249, 15.250] | 100 |
| FORMA-Open, d_F cal. | 0.540 [0.491, 0.559] | 0.307 [0.290, 0.317] | 0.200 [0.190, 0.220] | 16.325 [15.425, 17.125] | 100 |
| NICP to a template, mm | 0.219 [0.174, 0.315] | 0.150 [0.125, 0.190] | 0.087 [0.070, 0.100] | 22.438 [20.575, 24.175] | 100 |

Paired deltas FORMA - competitor (best competitor by Spearman: Rigid ICP + Chamfer, mm (symmetric)):

| ours | competitor | delta Spearman | delta overlap@10 |
|---|---|---|---|
| FORMA-Open, d_F cal. | Rigid ICP + Chamfer, mm (symmetric) | -0.176 [-0.202, -0.145] | -0.190 [-0.220, -0.165] |

## Lettura (reading; descriptive, post hoc)

**Checks.** The same row in the same topology gives exactly 1 (Spearman and overlap) and 0 (rank change) for all
methods with same-topology distances: the maximum gap is 0. Pairwise NICP has no same-topology distances, so the check
does not apply. The FR GT as a method gives 1 by construction (minimum 1.000 in all domains). The GT has no noise
model: the "stability expected under the GT noise" cannot be computed. NoW, Stirling and REALY use the landmarks of the
benchmark (oracle).

**Cross-discretization** (reference original; order HIFI3D / FaceScape / FaceVerse with expressions / FaceVerse neutral).
- Levels of Compact s1 d_F cal.: stability Spearman 0.987 / 0.938 / 0.864 / 0.972; overlap@10 0.85 / 0.71 / 0.60 /
  0.85.
- Against rigid ICP in mm, Compact is more stable in Spearman: +0.039 / +0.062 / +0.006 (CI including 0) / +0.007.
  In overlap@10 it is equal or slightly above.
- Against NoW metrical it is less stable in Spearman (-0.005 / -0.043 / -0.021 on HIFI3D, FaceScape and FaceVerse
  neutral) and more so in overlap@10 (-0.06 / -0.15 / -0.08). The exception is FaceVerse with expressions, where
  Compact is above NoW (+0.018).
- The most stable are the 3DMM fits (GNM: 0.995-0.997 on HIFI3D) and the landmark protocols (Stirling, NoW): all go
  through a registration or a common model, and some use the oracle landmarks.
- Full and Open are less stable than Compact; on FaceVerse neutral they are also less stable than ICP (Full -0.105,
  Open -0.070 in Spearman).

**Cross-template, common support** (reference: the native template).
- Levels of Compact s1: 0.973 / 0.959 / 0.954 (HIFI3D / FaceScape / FaceVerse).
- Compact is more stable than ICP in Spearman (+0.016 / +0.009 / +0.024) and equal to or slightly above NoW (+0.008 /
  +0.002 with a CI including 0 / +0.011). In overlap@10 it stays below NoW on HIFI3D and FaceScape (-0.027, -0.059).
- On the templates not seen by Compact only, NoW is above Compact on HIFI3D and FaceScape (0.970 against 0.968 and
  0.945) and below on FaceVerse.
- Full and Open are less stable than ICP on FaceScape (-0.118 and -0.095) and roughly equal elsewhere.

**Cross-template, full patch** (different extents).
- All drop. ICP (0.737 / 0.828 / 0.762) is more stable than Compact (0.534 / 0.620 / 0.724; delta -0.19 / -0.20 /
  -0.03) and than Open.
- Full is the only encoder equal to or above ICP: +0.126 on HIFI3D, -0.038 on FaceScape, +0.027 (CI including 0) on
  FaceVerse.

**Answer to the question.**
- FORMA-Compact orders the other identities more stably than rigid ICP when only the discretization, or the
  connectivity on a common support, changes. With NoW metrical, on common support in the cross-template, it is about
  equal.
- It is NOT more stable than the 3DMM fits and the landmark protocols in the cross-discretization. In overlap@10 (the
  10 nearest neighbours) it is almost always below NoW.
- When the extent of the patch changes it is less stable than ICP; Full is the exception.
- Full and Open are in general less stable than Compact on common support; they are more stable than Compact only with
  the full patch (Full).

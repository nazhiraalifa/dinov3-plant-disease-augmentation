# Table VI: Pixel-Level Shift Statistics and Wasserstein-1 Reduction

## Descriptive Summary (10,562 Images)

| dataset | role | n_images | saturation_mean | saturation_std | saturation_median | border_edge_density_mean | border_edge_density_std | border_edge_density_median | foreground_occupancy_mean | foreground_occupancy_std | foreground_occupancy_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Train | 1868 | 0.2652 | 0.0662 | 0.2595 | 0.08 | 0.0587 | 0.0693 | 0.3045 | 0.1758 | 0.2734 |
| E2 | Train | 1868 | 0.4297 | 0.0976 | 0.4241 | 0.1691 | 0.0754 | 0.1649 | 0.2303 | 0.123 | 0.213 |
| E3 | Train | 1868 | 0.2606 | 0.0716 | 0.2512 | 0.0154 | 0.0127 | 0.0129 | 0.3644 | 0.1658 | 0.358 |
| E4 | Train | 1868 | 0.4202 | 0.1082 | 0.4095 | 0.0837 | 0.0543 | 0.0741 | 0.2938 | 0.1244 | 0.2789 |
| E5 | Train | 1488 | 0.4257 | 0.15 | 0.4184 | 0.1046 | 0.0612 | 0.0941 | 0.3005 | 0.1337 | 0.2825 |
| Test1_PlantDoc | Test | 1174 | 0.4173 | 0.1453 | 0.4029 | 0.1107 | 0.0649 | 0.1006 | 0.2931 | 0.1255 | 0.277 |
| Test2_PlantCity | Test | 428 | 0.4176 | 0.0895 | 0.4239 | 0.1178 | 0.0463 | 0.1252 | 0.2999 | 0.1263 | 0.2907 |

## Wasserstein-1 Distance and Shift Reduction vs. E1

| test_set | experiment | W_saturation | shift_red_pct_saturation | W_border_edge_density | shift_red_pct_border_edge_density | W_foreground_occupancy | shift_red_pct_foreground_occupancy | mean_shift_red_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Test1_PlantDoc | E1 | 0.1523 | 0.0 | 0.0307 | 0.0 | 0.0435 | 0.0 | 0.0 |
| Test1_PlantDoc | E2 | 0.0433 | 71.53 | 0.0584 | -89.87 | 0.0628 | -44.33 | -20.89 |
| Test1_PlantDoc | E3 | 0.1569 | -3.06 | 0.0953 | -210.1 | 0.0726 | -66.8 | -93.32 |
| Test1_PlantDoc | E4 | 0.0312 | 79.49 | 0.027 | 12.15 | 0.0035 | 92.0 | 61.22 |
| Test1_PlantDoc | E5 | 0.0098 | 93.58 | 0.0064 | 79.14 | 0.0081 | 81.45 | 84.73 |
| Test2_PlantCity | E1 | 0.1524 | 0.0 | 0.0395 | 0.0 | 0.0461 | 0.0 | 0.0 |
| Test2_PlantCity | E2 | 0.0156 | 89.74 | 0.0516 | -30.82 | 0.0696 | -50.8 | 2.71 |
| Test2_PlantCity | E3 | 0.157 | -3.03 | 0.1024 | -159.36 | 0.073 | -58.11 | -73.5 |
| Test2_PlantCity | E4 | 0.0188 | 87.65 | 0.0345 | 12.73 | 0.0103 | 77.76 | 59.38 |
| Test2_PlantCity | E5 | 0.0514 | 66.28 | 0.0212 | 46.28 | 0.0108 | 76.5 | 63.02 |

"""Explanatory pixel-level shift analysis (HSV saturation, border edge density, Lab-Otsu
foreground occupancy), Wasserstein-1 distances, Spearman rank alignment, and paired
bootstrap + Holm-Bonferroni McNemar significance testing.

Usage (fast verification from archived per-image CSV):
    python src/run_shift_and_significance.py \
        --per-image-csv results/shift_metrics_per_image_lab_otsu.csv \
        --results-csv results/REKAP_ALL_EXPERIMENTS_E1_to_E5.csv \
        --output-dir results/verified_shift
"""

import argparse
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr, wasserstein_distance


def compute_pixel_metrics_single(img_path: Path) -> Dict[str, float]:
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unreadable image: {img_path}")
    bgr = cv2.resize(bgr, (224, 224))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean() / 255.0)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200) > 0
    h, _ = edges.shape
    b = max(1, int(0.10 * h))
    border = np.zeros_like(edges, dtype=bool)
    border[:b, :] = True; border[-b:, :] = True; border[:, :b] = True; border[:, -b:] = True
    border_edge_density = float(edges[border].mean())

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    _, otsu_mask = cv2.threshold(lab[:, :, 1], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fg_occupancy = float((otsu_mask > 0).mean())

    return {
        "saturation": saturation,
        "border_edge_density": border_edge_density,
        "foreground_occupancy": fg_occupancy,
    }


def mcnemar_continuity_corrected(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n01 = int(np.sum((~corr_a) & corr_b))
    n10 = int(np.sum(corr_a & (~corr_b)))
    denom = n01 + n10
    stat = ((abs(n01 - n10) - 1.0) ** 2) / denom if denom > 0 else 0.0
    p_val = float(chi2.sf(stat, df=1)) if denom > 0 else 1.0
    return {"n01_improved": n01, "n10_worsened": n10, "chi2_stat": stat, "p_value": p_val}


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def recompute_shift_from_csv(per_image_csv: Path, results_csv: Path, output_dir: Path) -> None:
    df = pd.read_csv(per_image_csv)
    res = pd.read_csv(results_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    sum_rows = []
    for ds in ["E1", "E2", "E3", "E4", "E5", "Test1_PlantDoc", "Test2_PlantCity"]:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        sum_rows.append({
            "dataset": ds, "role": sub["role"].iloc[0], "n_images": len(sub),
            "saturation_mean": round(sub["saturation"].mean(), 4),
            "saturation_std": round(sub["saturation"].std(ddof=1), 4),
            "border_edge_density_mean": round(sub["border_edge_density"].mean(), 4),
            "border_edge_density_std": round(sub["border_edge_density"].std(ddof=1), 4),
            "foreground_occupancy_mean": round(sub["foreground_occupancy"].mean(), 4),
            "foreground_occupancy_std": round(sub["foreground_occupancy"].std(ddof=1), 4),
        })
    pd.DataFrame(sum_rows).to_csv(output_dir / "shift_summary_stats.csv", index=False)

    dist_rows = []
    for te in ["Test1_PlantDoc", "Test2_PlantCity"]:
        te_sub = df[df["dataset"] == te]
        e1_sub = df[df["dataset"] == "E1"]
        w1_base = {m: wasserstein_distance(e1_sub[m], te_sub[m]) for m in ["saturation", "border_edge_density", "foreground_occupancy"]}
        for exp in ["E1", "E2", "E3", "E4", "E5"]:
            tr_sub = df[df["dataset"] == exp]
            row = {"test_set": te, "experiment": exp}
            reds = []
            for m in ["saturation", "border_edge_density", "foreground_occupancy"]:
                w = wasserstein_distance(tr_sub[m], te_sub[m])
                red = (w1_base[m] - w) / w1_base[m] * 100.0 if w1_base[m] > 0 else 0.0
                row[f"W_{m}"] = round(w, 4)
                row[f"shift_red_pct_{m}"] = round(red, 2)
                reds.append(red)
            row["mean_shift_red_pct"] = round(float(np.mean(reds)), 2)
            dist_rows.append(row)
    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(output_dir / "shift_distance_vs_E1.csv", index=False)

    merged = res.merge(df_dist, on=["test_set", "experiment"])
    e1_lookup = merged[merged["experiment"] == "E1"].set_index("test_set")
    merged["gain_macro_f1"] = merged.apply(lambda r: round(r["macro_f1_mean"] - e1_lookup.loc[r["test_set"], "macro_f1_mean"], 2), axis=1)
    merged["gain_weighted_f1"] = merged.apply(lambda r: round(r["weighted_f1_mean"] - e1_lookup.loc[r["test_set"], "weighted_f1_mean"], 2), axis=1)

    sp_rows = []
    for te in ["Test1_PlantDoc", "Test2_PlantCity"]:
        for scope, exps in [("All (E1-E5)", ["E1", "E2", "E3", "E4", "E5"]), ("Controlled (E1-E4)", ["E1", "E2", "E3", "E4"])]:
            sub = merged[(merged["test_set"] == te) & (merged["experiment"].isin(exps))]
            for sm in ["shift_red_pct_saturation", "shift_red_pct_border_edge_density", "shift_red_pct_foreground_occupancy", "mean_shift_red_pct"]:
                for pm in ["gain_weighted_f1", "gain_macro_f1"]:
                    rho, pval = spearmanr(sub[sm], sub[pm])
                    sp_rows.append({
                        "test_set": te, "scope": scope, "shift_metric": sm.replace("shift_red_pct_", ""),
                        "perf_metric": pm, "spearman_rho": round(float(rho), 4), "p_value": round(float(pval), 4),
                    })
    pd.DataFrame(sp_rows).to_csv(output_dir / "spearman_alignment_shift_vs_f1.csv", index=False)
    print(f"Verified shift stats, Wasserstein distances, and Spearman alignment saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute shift distances and Spearman rank alignment.")
    parser.add_argument("--per-image-csv", type=Path, default=Path("results/shift_metrics_per_image_lab_otsu.csv"))
    parser.add_argument("--results-csv", type=Path, default=Path("results/REKAP_ALL_EXPERIMENTS_E1_to_E5.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/verified_shift"))
    args = parser.parse_args()
    recompute_shift_from_csv(args.per_image_csv, args.results_csv, args.output_dir)


if __name__ == "__main__":
    main()

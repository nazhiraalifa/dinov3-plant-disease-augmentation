"""Reproduce all publication figures (Fig. 1-4) and Markdown summary tables directly
from the archived CSV files in `results/`.

Usage:
    python src/reproduce_tables_and_figures.py
"""

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8


def generate_fig1_framework(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=300)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.95)
    ax.axis("off")

    C_DATA, C_DATA_E = "#EBF3FA", "#1F4E79"
    C_PROC, C_PROC_E = "#F1F5F9", "#475569"
    C_FROZ, C_FROZ_E = "#E0F2F1", "#0F766E"
    C_TRN, C_TRN_E = "#FFF7ED", "#C2410C"
    C_EVL, C_EVL_E = "#F5F3FF", "#6D28D9"

    def box(x, y, w, h, title, fc, ec, sub="", fs=8.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.09",
                                    facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3))
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A", zorder=4)
            ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=fs - 1.1, color="#334155", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A", zorder=4)

    def arrow(x1, y1, x2, y2, col="#334155", lw=1.3):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.2", color=col, linewidth=lw, zorder=2))

    ax.text(6.8, 5.72, "Controlled Laboratory-to-Field Evaluation & Shift Analysis Pipeline (E1-E5, Frozen DINOv3)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0F172A")
    for sx, lbl in [(1.15, "1. Data & Cleaning"), (4.10, "2. Training Conditions (E1-E5)"), (7.05, "3. Feature & Probe"),
                    (9.75, "4. External Field Test"), (12.35, "5. Evaluation & Shift")]:
        ax.text(sx, 5.32, lbl, ha="center", va="center", fontsize=8.9, fontweight="bold", color="#1F4E79")

    box(0.15, 4.15, 2.0, 0.85, "Source Datasets", C_DATA, C_DATA_E, "PlantVillage (Lab, 2,335)\nPlantSeg (Field, 1,861)")
    box(0.15, 2.92, 2.0, 0.88, "Alignment, Cleaning\n& pHash Dedup", C_PROC, C_PROC_E, "7 species, 17 classes\nManual & pHash check", fs=8.2)
    box(0.15, 1.70, 2.0, 0.88, "80/20 Split &\nPreprocessing", C_PROC, C_PROC_E, "Clean val (no aug)\n224x224, ImageNet norm", fs=8.2)
    arrow(1.15, 4.15, 1.15, 3.83); arrow(1.15, 2.92, 1.15, 2.61)

    conds = [
        (4.35, "E1: PlantVillage Baseline", "Unmodified lab images (n=1,868)", C_DATA, C_DATA_E),
        (3.50, "E2: PlantVillage + ECA", "u2net mask + VegAnn bg/comp (n=1,868)", C_PROC, C_PROC_E),
        (2.65, "E3: PlantVillage + AQA (V9)", "Down-samp, blur, noise, exp. (n=1,868)", C_PROC, C_PROC_E),
        (1.80, "E4: PlantVillage + ECA -> AQA", "Sequential E2 + AQA V9 (n=1,868)", C_PROC, C_PROC_E),
        (0.95, "E5: PlantSeg Reference", "Real field images, no aug (n=1,488)", C_DATA, C_DATA_E),
    ]
    ax.plot([2.18, 2.48], [2.14, 2.14], color="#334155", lw=1.3, zorder=2)
    ax.plot([2.48, 2.48], [1.28, 4.68], color="#334155", lw=1.3, zorder=2)
    for cy, t, s, fc, ec in conds:
        box(2.70, cy, 2.80, 0.66, t, fc, ec, s, fs=8.0)
        arrow(2.48, cy + 0.33, 2.68, cy + 0.33)
        ax.plot([5.53, 5.80], [cy + 0.33, cy + 0.33], color="#334155", lw=1.3, zorder=2)
    ax.plot([5.80, 5.80], [1.28, 4.68], color="#334155", lw=1.3, zorder=2)
    arrow(5.80, 3.50, 6.05, 3.50)

    box(6.08, 2.96, 1.95, 1.08, "DINOv3 ViT-S/16\n[FROZEN]", C_FROZ, C_FROZ_E, "LVD-1689M weights\n384-d CLS token", fs=8.7)
    box(6.08, 1.46, 1.95, 1.08, "Linear Classifier\n[TRAINABLE]", C_TRN, C_TRN_E, "17-class CE + L2 (wd)\n3 seeds, clean val select", fs=8.7)
    arrow(7.05, 2.96, 7.05, 2.57)

    box(8.75, 3.52, 2.00, 0.85, "Test 1: PlantDoc", C_DATA, C_DATA_E, "17 classes (n=1,174)\nUnseen external field")
    box(8.75, 2.20, 2.00, 0.85, "Test 2: PlantCity", C_DATA, C_DATA_E, "6 overlap classes (n=428)\nUnseen external field")
    box(8.75, 0.96, 2.00, 0.80, "Identical Preprocessing", C_PROC, C_PROC_E, "224x224, ImageNet norm\nNo test augmentation", fs=8.0)
    ax.plot([8.06, 8.40], [2.00, 2.00], color="#334155", lw=1.3, zorder=2)
    ax.plot([8.40, 8.40], [2.00, 3.94], color="#334155", lw=1.3, zorder=2)
    arrow(8.40, 3.94, 8.73, 3.94); arrow(8.40, 2.62, 8.73, 2.62)
    arrow(9.75, 1.79, 9.75, 2.17, col="#64748B", lw=1.1)

    box(11.28, 3.48, 2.15, 0.96, "Metrics & Significance", C_EVL, C_EVL_E, "Macro-F1, W-F1, Acc, Bal-Acc\nBootstrap 95% CI, McNemar", fs=8.2)
    box(11.28, 2.12, 2.15, 1.00, "Pixel-Level Shift &\nSpearman Alignment", C_EVL, C_EVL_E, "Sat., Border Edge, Fg-Occ\nWasserstein W1 vs. Delta F1", fs=8.1)
    box(11.28, 0.94, 2.15, 0.82, "RQ1-RQ3 Synthesis", C_EVL, C_EVL_E, "Individual, Synergy &\nGap Closed vs. E5", fs=8.2)
    ax.plot([10.78, 11.02], [3.94, 3.94], color="#334155", lw=1.3, zorder=2)
    ax.plot([10.78, 11.02], [2.62, 2.62], color="#334155", lw=1.3, zorder=2)
    ax.plot([11.02, 11.02], [2.62, 3.94], color="#334155", lw=1.3, zorder=2)
    arrow(11.02, 3.94, 11.26, 3.94); arrow(11.02, 2.62, 11.26, 2.62)
    arrow(12.35, 3.48, 12.35, 3.15); arrow(12.35, 2.12, 12.35, 1.79)

    lx = 0.85
    for fc, ec, lbl in [(C_DATA, C_DATA_E, "Dataset / Partition"), (C_PROC, C_PROC_E, "Preprocessing / Augmentation"),
                        (C_FROZ, C_FROZ_E, "Frozen Foundation Backbone"), (C_TRN, C_TRN_E, "Trainable Linear Head"),
                        (C_EVL, C_EVL_E, "Evaluation, Stats & Shift")]:
        ax.add_patch(FancyBboxPatch((lx, 0.16), 0.28, 0.22, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(lx + 0.36, 0.27, lbl, ha="left", va="center", fontsize=8.1, color="#1E293B")
        lx += 2.45

    plt.tight_layout(pad=0.15)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig2_results(df_res: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300, sharey=True)
    exps = ["E1", "E2", "E3", "E4", "E5"]
    exp_labels = ["E1\nBaseline", "E2\n+ECA", "E3\n+AQA (V9)", "E4\n+ECA->AQA", "E5\nPlantSeg"]
    metrics = [
        ("macro_f1", "Macro-F1 (Primary)", "#1F4E79"),
        ("weighted_f1", "Weighted-F1", "#2E75B6"),
        ("accuracy", "Accuracy", "#5B9BD5"),
        ("balanced_acc", "Balanced Acc.", "#A5B8D0"),
    ]
    x = np.arange(len(exps)); width = 0.19

    for ax, (ts_key, ts_title) in zip(axes, [
        ("Test1_PlantDoc", "(a) PlantDoc External Test Set (17 classes, n = 1,174)"),
        ("Test2_PlantCity", "(b) PlantCity External Test Set (6 overlap classes, n = 428)"),
    ]):
        sub = df_res[df_res["test_set"] == ts_key].set_index("experiment").loc[exps]
        for i, (mkey, mlabel, col) in enumerate(metrics):
            means, stds = sub[f"{mkey}_mean"].values, sub[f"{mkey}_std"].values
            bars = ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=2.3,
                          label=mlabel, color=col, edgecolor="#222222", linewidth=0.5,
                          error_kw={"elinewidth": 0.85, "ecolor": "#111111"})
            if mkey == "macro_f1":
                for b, val, sd in zip(bars, means, stds):
                    ax.text(b.get_x() + b.get_width() / 2, val + sd + 1.4, f"{val:.1f}",
                            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F2C4C")
        ax.set_title(ts_title, fontsize=10.0, fontweight="bold", pad=8, color="#0F172A")
        ax.set_xticks(x); ax.set_xticklabels(exp_labels, fontsize=8.4); ax.set_ylim(0, 84)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    axes[0].text(3.85, 77.5, "*** vs. E1-E4\n(p_Holm < 0.001)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1F4E79",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF3FA", edgecolor="#1F4E79", lw=0.7))
    axes[1].text(2.0, 23.5, "*** drop\nvs. E1", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#991B1B")
    axes[1].text(3.0, 45.0, "*** vs. E1-E3\n(p_Holm < 0.001;\nn.s. vs. E5)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#059669", lw=0.7))
    axes[0].set_ylabel("Score (%, Mean +/- SD over 3 seeds)", fontsize=9.2, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig3_complementarity(df_res: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.1), dpi=300)
    for ax, (ts_key, ts_title, ymax, ymin) in zip(axes, [
        ("Test1_PlantDoc", "(a) PlantDoc: Delta vs. E1 Baseline (pp)", 4.8, -2.5),
        ("Test2_PlantCity", "(b) PlantCity: Delta vs. E1 Baseline (pp)", 19.5, -10.5),
    ]):
        sub = df_res[df_res["test_set"] == ts_key].set_index("experiment")
        dm2 = sub.loc["E2", "macro_f1_mean"] - sub.loc["E1", "macro_f1_mean"]
        dm3 = sub.loc["E3", "macro_f1_mean"] - sub.loc["E1", "macro_f1_mean"]
        dm_add, dm4 = dm2 + dm3, sub.loc["E4", "macro_f1_mean"] - sub.loc["E1", "macro_f1_mean"]
        dw2 = sub.loc["E2", "weighted_f1_mean"] - sub.loc["E1", "weighted_f1_mean"]
        dw3 = sub.loc["E3", "weighted_f1_mean"] - sub.loc["E1", "weighted_f1_mean"]
        dw_add, dw4 = dw2 + dw3, sub.loc["E4", "weighted_f1_mean"] - sub.loc["E1", "weighted_f1_mean"]

        cats = ["E2\n(ECA)", "E3\n(AQA V9)", "Expected\nAdditive\n(E2+E3)", "E4\nObserved\n(ECA->AQA)"]
        xm = np.arange(len(cats)); w = 0.34
        b1 = ax.bar(xm - w / 2, [dm2, dm3, dm_add, dm4], w, color=["#1F4E79", "#B91C1C", "#64748B", "#0D9488"], edgecolor="#1E293B", linewidth=0.7)
        b2 = ax.bar(xm + w / 2, [dw2, dw3, dw_add, dw4], w, color=["#60A5FA", "#F87171", "#CBD5E1", "#5EEAD4"], edgecolor="#1E293B", linewidth=0.7, hatch="///")
        ax.axhline(0, color="#0F172A", linewidth=1.0)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height(); va = "bottom" if h >= 0 else "top"
                off = (ymax - ymin) * 0.025 if h >= 0 else -(ymax - ymin) * 0.025
                ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.8, fontweight="bold", color="#1E293B")
        ax.set_title(ts_title, fontsize=10.0, fontweight="bold", pad=8)
        ax.set_xticks(xm); ax.set_xticklabels(cats, fontsize=8.4); ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8"); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        inter_m = dm4 - dm_add
        if ts_key == "Test1_PlantDoc":
            ax.text(2.45, 3.65, f"Sub-additive\n(Interaction: {inter_m:+.2f} pp M-F1;\nE4 vs. E2 n.s., p_Holm=0.42)",
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.8))
        else:
            ax.text(1.30, 15.2, f"Super-additive Synergy\n(Interaction: {inter_m:+.2f} pp M-F1;\nE4 > E1, E2, E3, p_Holm<0.001)",
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color="#065F46",
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#059669", lw=0.8))

    axes[0].set_ylabel("Performance Change vs. E1 (pp)", fontsize=9.0, fontweight="bold")
    p1 = mpatches.Patch(facecolor="#475569", edgecolor="#1E293B", label="Delta Macro-F1 (Solid)")
    p2 = mpatches.Patch(facecolor="#CBD5E1", edgecolor="#1E293B", hatch="///", label="Delta Weighted-F1 (Hatched)")
    fig.legend(handles=[p1, p2], loc="lower center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig4_shift(df_sum: pd.DataFrame, df_dist: pd.DataFrame, df_align: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), dpi=300)
    ax = axes[0]
    train_ds = ["E1", "E2", "E3", "E4", "E5"]
    s_df = df_sum.set_index("dataset")
    x_pos = np.arange(len(train_ds)); bw = 0.24
    ax.bar(x_pos - bw, [s_df.loc[d, "saturation_mean"] for d in train_ds], bw, label="Saturation", color="#1F4E79", edgecolor="#1E293B", lw=0.6)
    ax.bar(x_pos, [s_df.loc[d, "border_edge_density_mean"] for d in train_ds], bw, label="Border Edge", color="#D97706", edgecolor="#1E293B", lw=0.6)
    ax.bar(x_pos + bw, [s_df.loc[d, "foreground_occupancy_mean"] for d in train_ds], bw, label="Fg Occupancy", color="#0D9488", edgecolor="#1E293B", lw=0.6)
    m_sat = (s_df.loc["Test1_PlantDoc", "saturation_mean"] + s_df.loc["Test2_PlantCity", "saturation_mean"]) / 2
    m_edg = (s_df.loc["Test1_PlantDoc", "border_edge_density_mean"] + s_df.loc["Test2_PlantCity", "border_edge_density_mean"]) / 2
    m_occ = (s_df.loc["Test1_PlantDoc", "foreground_occupancy_mean"] + s_df.loc["Test2_PlantCity", "foreground_occupancy_mean"]) / 2
    ax.axhline(m_sat, color="#1F4E79", linestyle="--", lw=1.2, alpha=0.85)
    ax.axhline(m_edg, color="#D97706", linestyle="--", lw=1.2, alpha=0.85)
    ax.axhline(m_occ, color="#0D9488", linestyle="--", lw=1.2, alpha=0.85)
    ax.text(4.52, m_sat, f" Field\n {m_sat:.2f}", fontsize=7.0, color="#1F4E79", fontweight="bold", ha="left", va="center")
    ax.text(4.52, m_occ, f" Field\n {m_occ:.2f}", fontsize=7.0, color="#0D9488", fontweight="bold", ha="left", va="center")
    ax.text(4.52, m_edg, f" Field\n {m_edg:.2f}", fontsize=7.0, color="#B45309", fontweight="bold", ha="left", va="center")
    ax.set_title("(a) Pixel Statistics vs. Field Targets", fontsize=9.6, fontweight="bold", pad=7)
    ax.set_xticks(x_pos); ax.set_xticklabels(train_ds, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Mean Statistic [0-1]", fontsize=8.6, fontweight="bold")
    ax.set_xlim(-0.55, 5.45); ax.set_ylim(0, 0.55); ax.grid(axis="y", linestyle=":", alpha=0.5); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.9)

    ax = axes[1]
    exps_b = ["E2", "E3", "E4", "E5"]; xb = np.arange(len(exps_b)); wb = 0.35
    pd_red = [df_dist[(df_dist["test_set"] == "Test1_PlantDoc") & (df_dist["experiment"] == e)]["mean_shift_red_pct"].iloc[0] for e in exps_b]
    pc_red = [df_dist[(df_dist["test_set"] == "Test2_PlantCity") & (df_dist["experiment"] == e)]["mean_shift_red_pct"].iloc[0] for e in exps_b]
    b_pd = ax.bar(xb - wb / 2, pd_red, wb, label="vs. PlantDoc", color="#2563EB", edgecolor="#1E293B", lw=0.6)
    b_pc = ax.bar(xb + wb / 2, pc_red, wb, label="vs. PlantCity", color="#059669", edgecolor="#1E293B", lw=0.6)
    ax.axhline(0, color="#0F172A", lw=1.0)
    for bars in (b_pd, b_pc):
        for bar in bars:
            h = bar.get_height(); va = "bottom" if h >= 0 else "top"; off = 3.5 if h >= 0 else -3.5
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.0f}%", ha="center", va=va, fontsize=7.4, fontweight="bold", color="#1E293B")
    ax.set_title("(b) Mean Wasserstein Shift Reduction (%)", fontsize=9.6, fontweight="bold", pad=7)
    ax.set_xticks(xb); ax.set_xticklabels(exps_b, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Mean Shift Reduction vs. E1 (%)", fontsize=8.6, fontweight="bold")
    ax.set_ylim(-115, 108); ax.grid(axis="y", linestyle=":", alpha=0.5); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    ax = axes[2]
    for ts_key, col, marker, lbl_short in [
        ("Test1_PlantDoc", "#2563EB", "o", "PlantDoc (rho=0.70, p=0.19)"),
        ("Test2_PlantCity", "#059669", "s", "PlantCity (rho=0.90*, E1-E4 rho=1.00)"),
    ]:
        sub_a = df_align[df_align["test_set"] == ts_key]
        ax.scatter(sub_a["mean_shift_red_pct"], sub_a["gain_macro_f1"], s=55, color=col, marker=marker, edgecolor="#0F172A", linewidth=0.7, label=lbl_short, zorder=4)
        sub_s = sub_a.sort_values("mean_shift_red_pct")
        ax.plot(sub_s["mean_shift_red_pct"], sub_s["gain_macro_f1"], color=col, linestyle="--", alpha=0.55, lw=1.2, zorder=3)
        for _, r in sub_a.iterrows():
            e = r["experiment"]; dx, dy = 0, 1.4
            if ts_key == "Test1_PlantDoc" and e == "E1": dx, dy = 11, -1.7
            elif ts_key == "Test1_PlantDoc" and e == "E4": dx, dy = 14, -1.9
            elif ts_key == "Test1_PlantDoc" and e == "E5": dx, dy = -13, -1.5
            elif ts_key == "Test2_PlantCity" and e == "E1": dx, dy = -11, 1.4
            elif ts_key == "Test2_PlantCity" and e == "E4": dx, dy = -13, 1.5
            elif ts_key == "Test2_PlantCity" and e == "E5": dx, dy = 12, -1.7
            ax.text(r["mean_shift_red_pct"] + dx, r["gain_macro_f1"] + dy, e, fontsize=7.6, fontweight="bold", color=col, ha="center", va="center")
    ax.axhline(0, color="#64748B", lw=0.8); ax.axvline(0, color="#64748B", lw=0.8)
    ax.set_title("(c) Shift Reduction vs. Delta Macro-F1", fontsize=9.6, fontweight="bold", pad=7)
    ax.set_xlabel("Mean Pixel Shift Reduction vs. E1 (%)", fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Delta Macro-F1 vs. E1 (pp)", fontsize=8.6, fontweight="bold")
    ax.set_xlim(-110, 105); ax.set_ylim(-11, 25); ax.grid(True, linestyle=":", alpha=0.5); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")
    plt.tight_layout(pad=0.7)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def df_to_markdown(df: pd.DataFrame, include_index: bool = False) -> str:
    if include_index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def export_markdown_tables(results_dir: Path, tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_res = pd.read_csv(results_dir / "REKAP_ALL_EXPERIMENTS_E1_to_E5.csv")
    df_sig = pd.read_csv(results_dir / "statistical_significance_tests.csv")
    df_sum = pd.read_csv(results_dir / "shift_summary_stats.csv")
    df_dist = pd.read_csv(results_dir / "shift_distance_vs_E1.csv")
    df_img = pd.read_csv(results_dir / "shift_metrics_per_image_lab_otsu.csv")

    ct = pd.crosstab(df_img["class_key"], df_img["dataset"])[["E1", "E5", "Test1_PlantDoc", "Test2_PlantCity"]]
    ct.loc["TOTAL"] = ct.sum()
    (tables_dir / "table1_class_counts.md").write_text("# Table I: Class Counts\n\n" + df_to_markdown(ct, include_index=True) + "\n", encoding="utf-8")

    t4 = df_res[["test_set", "experiment", "Macro_F1 (Mean±Std)", "Weighted_F1 (Mean±Std)", "Accuracy (Mean±Std)", "balanced_acc_mean", "best_lr", "best_wd"]]
    (tables_dir / "table4_main_results.md").write_text("# Table IV: Cross-Dataset Results (3 Seeds)\n\n" + df_to_markdown(t4) + "\n", encoding="utf-8")

    t5 = df_sig[["test_set", "RQ", "comparison", "delta_wf1", "wf1_ci95_low", "wf1_ci95_high", "p_holm_wf1", "delta_mf1", "mcnemar_n01_improved", "mcnemar_n10_worsened", "p_holm_mcnemar", "sig_wf1_holm"]]
    (tables_dir / "table5_significance_tests.md").write_text("# Table V: Paired Significance Tests (Holm-Bonferroni)\n\n" + df_to_markdown(t5) + "\n", encoding="utf-8")

    (tables_dir / "table6_shift_analysis.md").write_text(
        "# Table VI: Pixel-Level Shift Statistics and Wasserstein-1 Reduction\n\n"
        "## Descriptive Summary (10,562 Images)\n\n" + df_to_markdown(df_sum) + "\n\n"
        "## Wasserstein-1 Distance and Shift Reduction vs. E1\n\n" + df_to_markdown(df_dist) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all paper figures and tables from results CSVs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    tbl_dir = args.results_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    df_res = pd.read_csv(args.results_dir / "REKAP_ALL_EXPERIMENTS_E1_to_E5.csv")
    df_sum = pd.read_csv(args.results_dir / "shift_summary_stats.csv")
    df_dist = pd.read_csv(args.results_dir / "shift_distance_vs_E1.csv")
    df_align = pd.read_csv(args.results_dir / "alignment_shift_vs_f1.csv")

    generate_fig1_framework(fig_dir / "fig1_framework.png")
    generate_fig2_results(df_res, fig_dir / "fig2_results_comparison.png")
    generate_fig3_complementarity(df_res, fig_dir / "fig3_complementarity_delta.png")
    generate_fig4_shift(df_sum, df_dist, df_align, fig_dir / "fig4_shift_analysis.png")
    export_markdown_tables(args.results_dir, tbl_dir)
    print(f"Reproduced 4 figures in {fig_dir} and 4 Markdown tables in {tbl_dir}")


if __name__ == "__main__":
    main()

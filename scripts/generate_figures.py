"""
Generate figures from real experiment output.
Zero synthetic data except the random-baseline comparison curve.

Required files before running:
  experiments/results/master_results.csv      (from run_experiments.py)
  experiments/results/combined_importance.csv (from run_validation.py)
  experiments/results/validation_full.json    (from run_validation.py)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")

FIG_W = 3.5
FIG_H = 2.8
FIG_FONT = "DejaVu Serif"
FIG_FONTSIZE = 9

EXP_LABELS = {
    "baseline_no_interp": "Baseline",
    "ours_filter_only": "Filter",
    "ours_attention_only": "Attention",
    "ours_ig_only": "IG",
    "ours_combined": "Combined",
}
BAR_COLORS = {
    "baseline_no_interp": "#888888",
    "ours_filter_only":   "#7EB6D4",
    "ours_attention_only": "#4A90D9",
    "ours_ig_only":        "#2E6FAF",
    "ours_combined":       "#1A3F6F",
}


def _figure_style():
    plt.rcParams.update({
        "font.family": FIG_FONT,
        "font.size": FIG_FONTSIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save(fig, name: str):
    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    pdf_path = os.path.join(FIGURES_DIR, f"{name}.pdf")
    png_path = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    size_kb = os.path.getsize(pdf_path) / 1024
    print(f"  Saved {name}.pdf  ({size_kb:.0f} KB)")


# ── Figure 1 — Architecture diagram (pure patches/annotations, no axes) ───────

def fig1_architecture():
    fig = plt.figure(figsize=(7.0, 2.8), facecolor="white")
    ax = fig.add_axes([0.01, 0.05, 0.98, 0.90])
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.8, 4.2)
    ax.set_facecolor("white")
    ax.axis("off")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    boxes = [
        (1.1,  2.0, "scRNA-seq\n3000 genes",   "#FFF9C4"),
        (3.5,  2.0, "Soft Gene\nGating",         "#B3E5FC"),
        (5.9,  2.0, "Linear\n3000→128",      "#C8E6C9"),
        (8.3,  2.0, "3× Attention\nBlocks",  "#E1BEE7"),
        (11.5, 3.0, "Spatial Coords\n(2,)",        "#C8E6C9"),
        (11.5, 1.0, "Gene Importance\nScores",     "#B3E5FC"),
    ]
    hw, hh = 1.0, 0.55
    for x, y, label, color in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - hw, y - hh), hw * 2, hh * 2,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="#333333", linewidth=0.8,
        ))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5)

    arrow_kw = dict(arrowstyle="->", color="#333333", lw=0.8)
    for i in range(3):
        ax.annotate("", xy=(boxes[i + 1][0] - hw, boxes[i + 1][1]),
                    xytext=(boxes[i][0] + hw, boxes[i][1]),
                    arrowprops=arrow_kw)
    ax.annotate("", xy=(boxes[4][0] - hw, boxes[4][1]),
                xytext=(boxes[3][0] + hw, boxes[3][1]),
                arrowprops=arrow_kw)
    ax.annotate("", xy=(boxes[5][0] - hw, boxes[5][1]),
                xytext=(boxes[3][0] + hw, boxes[3][1]),
                arrowprops=dict(arrowstyle="->", color="#1A3F6F", lw=0.8))

    ax.text(0.1, 4.1, "InterpretableSELFFormer — 992K parameters",
            ha="left", va="top", fontsize=8.5, fontweight="bold")
    ax.text(11.5, 0.38,
            "↑ Validated vs Allen Brain Atlas markers",
            ha="center", va="top", fontsize=6.5, style="italic", color="#1A3F6F")

    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_architecture.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig1_architecture.pdf / .png  (300 dpi)")


# ── Figure 2 — Ablation bar chart (real data from master_results.csv) ───────

def fig2_ablation():
    _figure_style()
    csv_path = os.path.join(RESULTS_DIR, "master_results.csv")
    if not os.path.exists(csv_path):
        print(f"  WARNING: {csv_path} not found — cannot generate fig2_ablation.pdf")
        return

    df = pd.read_csv(csv_path)
    exps = df["experiment"].tolist()
    labels = [EXP_LABELS.get(e, e) for e in exps]
    colors = [BAR_COLORS.get(e, "#999999") for e in exps]
    x = np.arange(len(exps))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W * 2, FIG_H))

    # Left: median localization error (lower is better)
    ax = axes[0]
    bars = ax.bar(x, df["median_err_mean"], width * 2,
                  color=colors, edgecolor="black", linewidth=0.6,
                  yerr=df["median_err_std"], capsize=3, error_kw=dict(lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Median Loc. Error (norm.)")
    ax.set_title("(a) Localization Error ↓", fontsize=8)
    ax.set_ylim(0, df["median_err_mean"].max() * 1.25)

    # Annotate accuracy cost between baseline and combined
    base_val = df.loc[df["experiment"] == "baseline_no_interp", "median_err_mean"].values
    comb_val = df.loc[df["experiment"] == "ours_combined", "median_err_mean"].values
    if len(base_val) and len(comb_val):
        cost = float(comb_val[0] - base_val[0])
        base_x = exps.index("baseline_no_interp")
        comb_x = exps.index("ours_combined")
        y_ann = max(float(comb_val[0]), float(base_val[0])) + 0.005
        ax.annotate(
            f"+{cost:.3f}",
            xy=(comb_x, float(comb_val[0])),
            xytext=(base_x + (comb_x - base_x) / 2, y_ann + 0.01),
            ha="center", fontsize=6.5, color="#B22222",
            arrowprops=dict(arrowstyle="-", color="#B22222", lw=0.7),
        )

    # Right: marker overlap@50
    ax2 = axes[1]
    # baselines don't have overlap — show as 0
    overlap_mean = df["marker_overlap_50_mean"].fillna(0)
    overlap_std  = df["marker_overlap_50_std"].fillna(0)
    ax2.bar(x, overlap_mean, width * 2,
            color=colors, edgecolor="black", linewidth=0.6,
            yerr=overlap_std, capsize=3, error_kw=dict(lw=0.8))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("Marker Overlap @ k=50")
    ax2.set_title("(b) Marker Overlap ↑", fontsize=8)
    ax2.set_ylim(0, 1.0)

    fig.tight_layout()
    _save(fig, "fig2_ablation")


# ── Figure 3 — Gene importance bar chart (real data from combined_importance.csv) ──

def fig3_gene_importance():
    _figure_style()
    csv_path = os.path.join(RESULTS_DIR, "combined_importance.csv")
    if not os.path.exists(csv_path):
        print(f"  WARNING: {csv_path} not found — cannot generate fig3_gene_importance.pdf")
        return

    df = pd.read_csv(csv_path)
    # combined_score column should exist; fall back to first numeric col
    score_col = "combined_score" if "combined_score" in df.columns else df.select_dtypes("number").columns[0]
    df = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    top20 = df.head(20)

    is_marker_col = "is_known_marker" if "is_known_marker" in df.columns else None
    region_col    = "marker_region"   if "marker_region"   in df.columns else None

    colors = []
    for _, row in top20.iterrows():
        if is_marker_col and bool(row[is_marker_col]):
            colors.append("#E07070")   # coral red for known markers
        else:
            colors.append("#4A90D9")   # steel blue

    fig, ax = plt.subplots(figsize=(FIG_W, 4.2))
    y_pos = np.arange(len(top20))
    ax.barh(y_pos, top20[score_col].values[::-1], color=colors[::-1],
            edgecolor="none", height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top20["gene"].values[::-1], fontsize=7.5)
    ax.set_xlabel("Combined Importance Score")
    ax.set_title("Top 20 Genes — Combined Importance", fontsize=8.5)

    # Add region labels for known markers
    if is_marker_col and region_col:
        for i, (_, row) in enumerate(top20.iloc[::-1].iterrows()):
            if bool(row[is_marker_col]) and row[region_col]:
                score_val = float(row[score_col])
                ax.text(score_val + 0.002, i, str(row[region_col]),
                        va="center", fontsize=5.5, color="#8B0000")

    # Legend
    patch_marker = mpatches.Patch(color="#E07070", label="Known marker")
    patch_other  = mpatches.Patch(color="#4A90D9", label="Not in database")
    ax.legend(handles=[patch_marker, patch_other], fontsize=7, loc="lower right")

    # Dashed vertical line at score of the last known marker in top 20
    marker_scores = [float(row[score_col]) for _, row in top20.iterrows()
                     if is_marker_col and bool(row[is_marker_col])]
    if marker_scores:
        cutoff = min(marker_scores)
        ax.axvline(cutoff, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    fig.tight_layout()
    _save(fig, "fig3_gene_importance")


# ── Figure 4 — Marker enrichment curve (real data from validation_full.json) ─

def fig4_enrichment():
    _figure_style()
    json_path = os.path.join(RESULTS_DIR, "validation_full.json")
    csv_path  = os.path.join(RESULTS_DIR, "combined_importance.csv")

    if not os.path.exists(json_path):
        print(f"  WARNING: {json_path} not found — cannot generate fig4_enrichment.pdf")
        return
    if not os.path.exists(csv_path):
        print(f"  WARNING: {csv_path} not found — cannot generate fig4_enrichment.pdf")
        return

    with open(json_path) as f:
        vdata = json.load(f)

    combined_df = pd.read_csv(csv_path)
    score_col = "combined_score" if "combined_score" in combined_df.columns else \
                combined_df.select_dtypes("number").columns[0]
    combined_df = combined_df.sort_values(score_col, ascending=False).reset_index(drop=True)

    # Compute overlap curve for our method using marker database
    from src.data.marker_database import SpatialMarkerDatabase
    marker_db = SpatialMarkerDatabase()
    all_markers = set(marker_db.get_all_markers("mouse_brain"))
    n_markers = len(all_markers)
    n_total = len(combined_df)

    k_max = 100
    k_vals = list(range(1, k_max + 1))
    our_overlaps = []
    for k in k_vals:
        top_genes = set(combined_df.head(k)["gene"].tolist())
        frac = len(top_genes & all_markers) / max(1, n_markers)
        our_overlaps.append(frac)

    # Random baseline — numpy random allowed here per spec
    rng = np.random.RandomState(42)
    gene_list = combined_df["gene"].tolist()
    n_trials = 1000
    rand_arr = np.zeros((n_trials, k_max))
    for trial in range(n_trials):
        perm = rng.permutation(n_total)
        for k in k_vals:
            rand_genes = set(gene_list[i] for i in perm[:k])
            rand_arr[trial, k-1] = len(rand_genes & all_markers) / max(1, n_markers)
    rand_mean = rand_arr.mean(axis=0)
    rand_std  = rand_arr.std(axis=0)

    # p-values from validation_full.json for annotation
    k_annot = [20, 50, 100]
    k_annot_data = {}
    for k in k_annot:
        key = f"k{k}"
        if key in vdata.get("marker_overlap", {}):
            k_annot_data[k] = vdata["marker_overlap"][key]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(k_vals, our_overlaps, color="#1A3F6F", linewidth=1.8,
            label="Our method (combined)", zorder=3)
    ax.plot(k_vals, rand_mean, color="#888888", linewidth=1.2,
            linestyle="--", label="Random (1000 trials)", zorder=2)
    ax.fill_between(k_vals,
                    rand_mean - rand_std,
                    rand_mean + rand_std,
                    color="#888888", alpha=0.2, zorder=1)

    # Annotate key k points with p-values
    for k in k_annot:
        if k <= k_max and k in k_annot_data:
            ov = our_overlaps[k - 1]
            pv = k_annot_data[k]["pvalue"]
            pv_str = f"p={pv:.2e}" if pv < 0.01 else f"p={pv:.3f}"
            ax.plot(k, ov, "o", color="#1A3F6F", markersize=4, zorder=4)
            ax.annotate(f"k={k}\n{pv_str}", xy=(k, ov),
                        xytext=(k + 2, ov + 0.02),
                        fontsize=6, color="#1A3F6F",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#1A3F6F"))

    ax.set_xlabel("k (number of top genes)")
    ax.set_ylabel("Marker overlap fraction")
    ax.set_title("Marker Enrichment Curve", fontsize=8.5)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xlim(0, k_max)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save(fig, "fig4_enrichment")


if __name__ == "__main__":
    Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    print("Generating figures from real experimental data...\n")
    fig1_architecture()
    fig2_ablation()
    fig3_gene_importance()
    fig4_enrichment()
    print("\nAll figures generated.")

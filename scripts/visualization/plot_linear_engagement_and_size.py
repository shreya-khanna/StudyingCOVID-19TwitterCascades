"""
plot_linear_engagement_and_size.py
----------------------------------
Re-draws:
1. Engagement (likes and retweets; means and medians by depth for COVID Fake vs True)
   on LINEAR axes, with both full-scale and zoomed-in versions.
2. Cascade size (posts per claim for COVID Fake vs True) on LINEAR axes,
   with both full-scale and zoomed-in versions.

Outputs saved to figures/:
  - figures/engagement/engagement_linear_full.png
  - figures/engagement/engagement_linear_zoomed.png
  - figures/engagement/engagement_linear_combined.png
  - figures/cascade_structure/cascade_size_linear_full.png
  - figures/cascade_structure/cascade_size_linear_zoomed.png
  - figures/cascade_structure/cascade_size_linear_combined.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
ENGAGEMENT_DIR = FIG_DIR / "engagement"
CASCADE_DIR = FIG_DIR / "cascade_structure"
FIG_DIR.mkdir(exist_ok=True)
ENGAGEMENT_DIR.mkdir(exist_ok=True)
CASCADE_DIR.mkdir(exist_ok=True)

COLORS = {"COVID Fake": "#D9383A", "COVID True": "#1D3557"}

# =============================================================================
# 1. LOAD & PREPARE ENGAGEMENT DATA
# =============================================================================
prop_path = DATA_DIR / "claim_propagation" / "claim_propagation.csv"
prop_df = pd.read_csv(prop_path, low_memory=False)

covid = prop_df[prop_df["group"].isin([0, 1])].copy()
covid["depth"] = pd.to_numeric(covid["depth"], errors="coerce").fillna(0).astype(int)
covid["like_count"] = pd.to_numeric(covid["like_count"], errors="coerce").fillna(0)
covid["retweet_count"] = pd.to_numeric(covid["retweet_count"], errors="coerce").fillna(0)
covid["claim_type"] = covid["group"].map({0: "COVID True", 1: "COVID Fake"})

# Aggregate across all depths (0 to 6)
engagement_all = (
    covid.groupby(["depth", "claim_type"])
    .agg(
        mean_likes=("like_count", "mean"),
        median_likes=("like_count", "median"),
        mean_retweets=("retweet_count", "mean"),
        median_retweets=("retweet_count", "median"),
        n_posts=("tweet_id", "count"),
    )
    .reset_index()
)

depth_counts_all = covid.groupby("depth")["tweet_id"].count().sort_index()

# Depths 1-6 subset (beyond origin)
covid_non_origin = covid[covid["depth"] >= 1].copy()
depth_counts_non_origin = covid_non_origin.groupby("depth")["tweet_id"].count().sort_index()

print("Engagement Summary across All Depths (Linear Metrics):")
print(engagement_all.to_string(index=False))

# =============================================================================
# 2. PLOT ENGAGEMENT (LINEAR AXES): FULL, ZOOMED, & COMBINED
# =============================================================================
plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "grid.color": "#E5E5E5",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

def format_axis(ax, title, ylabel, xticks, xlabels):
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_xlabel("Cascade Depth (with post counts)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.set_facecolor("#FAFAFC")

# --- (A) FULL SCALE ENGAGEMENT (Depths 0-6) ---
fig_full, axes_full = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
fig_full.patch.set_facecolor("#FFFFFF")

ticks_all = depth_counts_all.index.tolist()
labels_all = [
    f"Depth {d}\n{'[Origin]\n' if d == 0 else ''}(n={depth_counts_all[d]:,})"
    for d in ticks_all
]

for ax, metric, title, ylbl in zip(
    axes_full,
    ["likes", "retweets"],
    ["A. Likes per Post (Full Linear Scale)", "B. Retweets per Post (Full Linear Scale)"],
    ["Mean / Median Likes", "Mean / Median Retweets"],
):
    format_axis(ax, title, ylbl, ticks_all, labels_all)
    # Highlight origin band
    ax.axvspan(-0.4, 0.4, color="#E2E8F0", alpha=0.5, zorder=1, label="_nolegend_")
    
    for ct, col in COLORS.items():
        sub = engagement_all[engagement_all["claim_type"] == ct].sort_values("depth")
        # Mean
        ax.plot(
            sub["depth"], sub[f"mean_{metric}"],
            color=col, linestyle="-", marker="o", linewidth=2.2, markersize=7,
            label=f"{ct} mean", zorder=4
        )
        # Median
        ax.plot(
            sub["depth"], sub[f"median_{metric}"],
            color=col, linestyle="--", marker="s", linewidth=1.8, markersize=6,
            label=f"{ct} median", zorder=4
        )
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=9, loc="upper right")
    
    # Text annotation highlighting outlier squashing
    ax.text(
        0.5, 0.55,
        "Notice: Depths 1–6 (means ≤ 550, medians ≤ 3)\nare squashed flat against y=0 by the\nhuge depth-0 origin post means (~25,000 likes).",
        transform=ax.transAxes, fontsize=9, color="#4A5568",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFBEB", edgecolor="#F59E0B", alpha=0.9),
        zorder=5
    )

fig_full.suptitle(
    "Engagement Across All Depths on LINEAR Scale (Outlier Squashing Demonstrated)",
    fontsize=14, fontweight="bold", y=1.02
)
fig_full.tight_layout()
fig_full.savefig(ENGAGEMENT_DIR / "engagement_linear_full.png", dpi=300, bbox_inches="tight")
plt.close(fig_full)
print(f"Saved: {FIG_DIR / 'engagement_linear_full.png'}")


# --- (B) ZOOMED-IN ENGAGEMENT (Depths 1-6 beyond origin) ---
fig_zoom, axes_zoom = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
fig_zoom.patch.set_facecolor("#FFFFFF")

ticks_non_origin = depth_counts_non_origin.index.tolist()
labels_non_origin = [
    f"Depth {d}\n(n={depth_counts_non_origin[d]:,})"
    for d in ticks_non_origin
]

sub_zoom = engagement_all[engagement_all["depth"] >= 1].copy()

for ax, metric, title, ylbl, ymax in zip(
    axes_zoom,
    ["likes", "retweets"],
    ["A. Likes per Post (Zoomed: Depths 1–6)", "B. Retweets per Post (Zoomed: Depths 1–6)"],
    ["Mean / Median Likes", "Mean / Median Retweets"],
    [620, 135],
):
    format_axis(ax, title, ylbl, ticks_non_origin, labels_non_origin)
    
    for ct, col in COLORS.items():
        sub = sub_zoom[sub_zoom["claim_type"] == ct].sort_values("depth")
        ax.plot(
            sub["depth"], sub[f"mean_{metric}"],
            color=col, linestyle="-", marker="o", linewidth=2.4, markersize=7,
            label=f"{ct} mean", zorder=4
        )
        ax.plot(
            sub["depth"], sub[f"median_{metric}"],
            color=col, linestyle="--", marker="s", linewidth=1.8, markersize=6,
            label=f"{ct} median", zorder=4
        )
    ax.set_ylim(bottom=-5, top=ymax)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=9, loc="upper left")
    
    # Annotate medians to show they are between 0 and 3
    ax.annotate(
        "Medians remain close to 0\n(0 to 3 across all depths)",
        xy=(3, 3), xytext=(2.2, ymax * 0.42),
        arrowprops=dict(facecolor="#4A5568", arrowstyle="->", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
        fontsize=8.5, color="#1E293B", zorder=5
    )

fig_zoom.suptitle(
    "Zoomed-In Engagement (Depths 1–6) on LINEAR Scale (Origin Depth 0 Excluded)",
    fontsize=14, fontweight="bold", y=1.02
)
fig_zoom.tight_layout()
fig_zoom.savefig(ENGAGEMENT_DIR / "engagement_linear_zoomed.png", dpi=300, bbox_inches="tight")
plt.close(fig_zoom)
print(f"Saved: {FIG_DIR / 'engagement_linear_zoomed.png'}")


# --- (C) COMBINED FIGURE (Full scale top row, Zoomed-in bottom row) ---
fig_comb, axes_comb = plt.subplots(2, 2, figsize=(15, 11))
fig_comb.patch.set_facecolor("#FFFFFF")

# Top row: Full scale
for ax, metric, title, ylbl in zip(
    axes_comb[0],
    ["likes", "retweets"],
    ["A1. Likes per Post (Full Linear Scale, Depths 0–6)", "A2. Retweets per Post (Full Linear Scale, Depths 0–6)"],
    ["Likes", "Retweets"],
):
    format_axis(ax, title, ylbl, ticks_all, labels_all)
    ax.axvspan(-0.4, 0.4, color="#E2E8F0", alpha=0.5, zorder=1)
    for ct, col in COLORS.items():
        sub = engagement_all[engagement_all["claim_type"] == ct].sort_values("depth")
        ax.plot(sub["depth"], sub[f"mean_{metric}"], color=col, linestyle="-", marker="o", lw=2, ms=6, label=f"{ct} mean")
        ax.plot(sub["depth"], sub[f"median_{metric}"], color=col, linestyle="--", marker="s", lw=1.6, ms=5, label=f"{ct} median")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")

# Bottom row: Zoomed in
for ax, metric, title, ylbl, ymax in zip(
    axes_comb[1],
    ["likes", "retweets"],
    ["B1. Likes per Post (Zoomed: Depths 1–6)", "B2. Retweets per Post (Zoomed: Depths 1–6)"],
    ["Likes", "Retweets"],
    [620, 135],
):
    format_axis(ax, title, ylbl, ticks_non_origin, labels_non_origin)
    for ct, col in COLORS.items():
        sub = sub_zoom[sub_zoom["claim_type"] == ct].sort_values("depth")
        ax.plot(sub["depth"], sub[f"mean_{metric}"], color=col, linestyle="-", marker="o", lw=2, ms=6, label=f"{ct} mean")
        ax.plot(sub["depth"], sub[f"median_{metric}"], color=col, linestyle="--", marker="s", lw=1.6, ms=5, label=f"{ct} median")
    ax.set_ylim(bottom=-5, top=ymax)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")

fig_comb.suptitle(
    "COVID Claim Engagement on LINEAR Axes: Full Scale (Top) vs. Zoomed Beyond Origin (Bottom)",
    fontsize=14, fontweight="bold", y=1.00
)
fig_comb.tight_layout()
fig_comb.savefig(ENGAGEMENT_DIR / "engagement_linear_combined.png", dpi=300, bbox_inches="tight")
plt.close(fig_comb)
print(f"Saved: {FIG_DIR / 'engagement_linear_combined.png'}")


# =============================================================================
# 3. LOAD & PREPARE CASCADE SIZE DATA
# =============================================================================
cascade_metrics_path = DATA_DIR / "cascade_shape_metrics.csv"
cascade_df = pd.read_csv(cascade_metrics_path)

print("\nCascade Size Summary (Linear Metrics):")
print(cascade_df.groupby("claim_type")["size"].describe().to_string())

# --- (D) FULL SCALE CASCADE SIZE ---
fig_size_full, ax_size_full = plt.subplots(figsize=(8, 6))
fig_size_full.patch.set_facecolor("#FFFFFF")
ax_size_full.set_facecolor("#FAFAFC")

# Boxplot + Stripplot
sns.boxplot(
    data=cascade_df, x="claim_type", y="size", hue="claim_type", legend=False,
    palette=COLORS, width=0.42, fliersize=4,
    boxprops=dict(alpha=0.75), ax=ax_size_full, zorder=2
)
sns.stripplot(
    data=cascade_df, x="claim_type", y="size",
    color="#1E293B", alpha=0.35, size=5, jitter=0.2, ax=ax_size_full, zorder=3
)

# Overlay Mean markers
for idx, ct in enumerate(["COVID True", "COVID Fake"]):
    sub_vals = cascade_df[cascade_df["claim_type"] == ct]["size"]
    mean_val = sub_vals.mean()
    ax_size_full.scatter([idx], [mean_val], color="#B91C1C" if ct == "COVID Fake" else "#0369A1",
                         marker="D", s=70, zorder=5, label="Mean" if idx == 0 else "_nolegend_")
    ax_size_full.annotate(
        f"Mean: {mean_val:.1f}\nMax: {sub_vals.max():,}",
        xy=(idx, sub_vals.max()), xytext=(idx + 0.18, sub_vals.max() * 0.92),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="#475569"),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1")
    )

ax_size_full.set_title("Total Cascade Size per Claim (Full LINEAR Scale)", fontsize=13, fontweight="bold", pad=12)
ax_size_full.set_xlabel("Claim Authenticity", fontsize=11, fontweight="bold")
ax_size_full.set_ylabel("Total Cascade Size (Posts per Claim)", fontsize=11, fontweight="bold")
ax_size_full.grid(True, alpha=0.6)
ax_size_full.set_ylim(bottom=0, top=16000)

# Outlier callout
ax_size_full.text(
    0.05, 0.88,
    "Extreme Outlier: COVID Fake claim reaching 15,096 posts\nsquashes the interquartile range (IQR 35–829) into the bottom 5%.",
    transform=ax_size_full.transAxes, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFBEB", edgecolor="#F59E0B")
)

fig_size_full.tight_layout()
fig_size_full.savefig(CASCADE_DIR / "cascade_size_linear_full.png", dpi=300, bbox_inches="tight")
plt.close(fig_size_full)
print(f"Saved: {FIG_DIR / 'cascade_size_linear_full.png'}")


# --- (E) ZOOMED-IN CASCADE SIZE (0 to 1,500 covering >85% of cascades) ---
fig_size_zoom, ax_size_zoom = plt.subplots(figsize=(8, 6))
fig_size_zoom.patch.set_facecolor("#FFFFFF")
ax_size_zoom.set_facecolor("#FAFAFC")

sns.boxplot(
    data=cascade_df, x="claim_type", y="size", hue="claim_type", legend=False,
    palette=COLORS, width=0.42, fliersize=4,
    boxprops=dict(alpha=0.75), ax=ax_size_zoom, zorder=2
)
sns.stripplot(
    data=cascade_df, x="claim_type", y="size",
    color="#1E293B", alpha=0.45, size=5, jitter=0.2, ax=ax_size_zoom, zorder=3
)

# Overlay Mean and Median markers with labels
for idx, ct in enumerate(["COVID True", "COVID Fake"]):
    sub_vals = cascade_df[cascade_df["claim_type"] == ct]["size"]
    mean_val = sub_vals.mean()
    median_val = sub_vals.median()
    q25 = sub_vals.quantile(0.25)
    q75 = sub_vals.quantile(0.75)
    
    ax_size_zoom.scatter([idx], [mean_val], color="#B91C1C" if ct == "COVID Fake" else "#0369A1",
                         marker="D", s=70, zorder=5, label="Mean" if idx == 0 else "_nolegend_")
    
    # Annotate stats
    ax_size_zoom.annotate(
        f"Median: {median_val:.0f}\nMean: {mean_val:.1f}\nIQR: [{q25:.0f}, {q75:.0f}]",
        xy=(idx, median_val), xytext=(idx + 0.25, 400 + idx * 250),
        arrowprops=dict(arrowstyle="->", lw=1.1, color="#334155"),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFFFF", edgecolor="#CBD5E1")
    )

ax_size_zoom.set_title("Total Cascade Size per Claim (Zoomed LINEAR Scale: 0–1,500)", fontsize=13, fontweight="bold", pad=12)
ax_size_zoom.set_xlabel("Claim Authenticity", fontsize=11, fontweight="bold")
ax_size_zoom.set_ylabel("Total Cascade Size (Posts per Claim)", fontsize=11, fontweight="bold")
ax_size_zoom.set_ylim(bottom=-10, top=1500)
ax_size_zoom.grid(True, alpha=0.6)

# Truncation note
fake_omitted = (cascade_df[cascade_df["claim_type"] == "COVID Fake"]["size"] > 1500).sum()
true_omitted = (cascade_df[cascade_df["claim_type"] == "COVID True"]["size"] > 1500).sum()
ax_size_zoom.text(
    0.04, 0.92,
    f"Zoomed to 0–1,500 to show distribution clearly.\nOutliers >1,500 omitted from view: COVID Fake = {fake_omitted}, COVID True = {true_omitted}.",
    transform=ax_size_zoom.transAxes, fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#CBD5E1")
)

fig_size_zoom.tight_layout()
fig_size_zoom.savefig(CASCADE_DIR / "cascade_size_linear_zoomed.png", dpi=300, bbox_inches="tight")
plt.close(fig_size_zoom)
print(f"Saved: {FIG_DIR / 'cascade_size_linear_zoomed.png'}")


# --- (F) COMBINED CASCADE SIZE FIGURE (Full scale left, Zoomed-in right) ---
fig_size_comb, axes_sc = plt.subplots(1, 2, figsize=(15, 6))
fig_size_comb.patch.set_facecolor("#FFFFFF")

# Left: Full linear scale
axes_sc[0].set_facecolor("#FAFAFC")
sns.boxplot(data=cascade_df, x="claim_type", y="size", hue="claim_type", legend=False, palette=COLORS, width=0.42, fliersize=4, ax=axes_sc[0], zorder=2)
sns.stripplot(data=cascade_df, x="claim_type", y="size", color="#1E293B", alpha=0.35, size=4.5, jitter=0.2, ax=axes_sc[0], zorder=3)
axes_sc[0].set_title("A. Full Linear Scale (0 to 16,000)", fontsize=12, fontweight="bold", pad=10)
axes_sc[0].set_ylabel("Cascade Size (Posts per Claim)", fontsize=10, fontweight="bold")
axes_sc[0].set_xlabel("Claim Authenticity", fontsize=10, fontweight="bold")
axes_sc[0].set_ylim(bottom=0, top=16000)
axes_sc[0].grid(True, alpha=0.6)
axes_sc[0].text(
    0.05, 0.86,
    "Outlier (15,096) squashes\nboxes down near 0.",
    transform=axes_sc[0].transAxes, fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFBEB", edgecolor="#F59E0B")
)

# Right: Zoomed linear scale
axes_sc[1].set_facecolor("#FAFAFC")
sns.boxplot(data=cascade_df, x="claim_type", y="size", hue="claim_type", legend=False, palette=COLORS, width=0.42, fliersize=4, ax=axes_sc[1], zorder=2)
sns.stripplot(data=cascade_df, x="claim_type", y="size", color="#1E293B", alpha=0.4, size=4.5, jitter=0.2, ax=axes_sc[1], zorder=3)
axes_sc[1].set_title("B. Zoomed Linear Scale (0 to 1,500)", fontsize=12, fontweight="bold", pad=10)
axes_sc[1].set_ylabel("Cascade Size (Posts per Claim)", fontsize=10, fontweight="bold")
axes_sc[1].set_xlabel("Claim Authenticity", fontsize=10, fontweight="bold")
axes_sc[1].set_ylim(bottom=-10, top=1500)
axes_sc[1].grid(True, alpha=0.6)

for idx, ct in enumerate(["COVID True", "COVID Fake"]):
    sub_vals = cascade_df[cascade_df["claim_type"] == ct]["size"]
    axes_sc[1].scatter([idx], [sub_vals.mean()], color="#B91C1C" if ct == "COVID Fake" else "#0369A1",
                       marker="D", s=65, zorder=5)
    axes_sc[1].annotate(
        f"Median: {sub_vals.median():.0f}\nMean: {sub_vals.mean():.1f}",
        xy=(idx, sub_vals.median()), xytext=(idx + 0.22, 500 + idx * 250),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="#334155"),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1")
    )

fig_size_comb.suptitle(
    "Cascade Size on LINEAR Axes: Full Scale (Left) vs. Zoomed-In to 0–1,500 (Right)",
    fontsize=14, fontweight="bold", y=1.02
)
fig_size_comb.tight_layout()
fig_size_comb.savefig(CASCADE_DIR / "cascade_size_linear_combined.png", dpi=300, bbox_inches="tight")
plt.close(fig_size_comb)
print(f"Saved: {FIG_DIR / 'cascade_size_linear_combined.png'}")

print("\nAll Task 1 linear engagement and cascade size figures successfully generated!")

"""
plot_engagement_with_origin.py
Regenerates the engagement-by-depth figure (Figure 5) including depth-0
(origin / seed posts) as the leftmost point, clearly annotated.

Reads: data/claim_propagation/claim_propagation.csv
Writes: figures/5b_engagement_with_origin.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import numpy as np

ROOT    = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "figures"
ENGAGEMENT_DIR = FIG_DIR / "engagement"
FIG_DIR.mkdir(exist_ok=True)
ENGAGEMENT_DIR.mkdir(exist_ok=True)

COLORS = {"COVID Fake": "#C0392B", "COVID True": "#1A3A5C"}
ORIGIN_ALPHA = 0.45   # visual de-emphasis for depth-0 region

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
prop_path = DATA_DIR / "claim_propagation" / "claim_propagation.csv"
df = pd.read_csv(prop_path, low_memory=False)

covid = df[df["group"].isin([0, 1])].copy()
covid["depth"]         = pd.to_numeric(covid["depth"],         errors="coerce").fillna(0).astype(int)
covid["like_count"]    = pd.to_numeric(covid["like_count"],    errors="coerce").fillna(0)
covid["retweet_count"] = pd.to_numeric(covid["retweet_count"], errors="coerce").fillna(0)
covid["has_like"]      = (covid["like_count"]    > 0).astype(int)
covid["has_retweet"]   = (covid["retweet_count"] > 0).astype(int)
covid["claim_type"]    = covid["group"].map({0: "COVID True", 1: "COVID Fake"})

# ---------------------------------------------------------------------------
# Summarise across ALL depths (0–6)
# ---------------------------------------------------------------------------
depth_summary = (
    covid.groupby(["depth", "claim_type"])
    .agg(
        n             = ("tweet_id",      "count"),
        mean_likes    = ("like_count",    "mean"),
        median_likes  = ("like_count",    "median"),
        pct_has_like  = ("has_like",      lambda x: x.mean() * 100),
        mean_retweets = ("retweet_count", "mean"),
        median_retweets=("retweet_count", "median"),
        pct_has_retweet=("has_retweet",   lambda x: x.mean() * 100),
    )
    .reset_index()
)

depth_counts = covid.groupby("depth")["tweet_id"].count().sort_index()
depths       = sorted(covid["depth"].unique())

# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------
print("\nEngagement summary (all depths, pooled across claim types):")
pooled = (
    covid.groupby("depth")
    .agg(
        n             = ("tweet_id",      "count"),
        mean_likes    = ("like_count",    "mean"),
        median_likes  = ("like_count",    "median"),
        pct_has_like  = ("has_like",      lambda x: x.mean() * 100),
        mean_retweets = ("retweet_count", "mean"),
        median_retweets=("retweet_count", "median"),
        pct_has_retweet=("has_retweet",   lambda x: x.mean() * 100),
    )
    .reset_index()
)
print(pooled.to_string(index=False))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
fig.patch.set_facecolor("#F8F9FA")
for ax in axes.flat:
    ax.set_facecolor("#F8F9FA")

def shade_origin(ax):
    """Light grey band behind depth-0 to signal it is the seed post."""
    ax.axvspan(-0.5, 0.5, color="#CCCCCC", alpha=0.25, zorder=0)

def plot_series(ax, data, y_col, label_suffix, ct, solid):
    sub = data[data["claim_type"] == ct].sort_values("depth")
    ls  = "-" if solid else "--"
    mk  = "o" if solid else "s"
    clipped = sub[y_col].clip(lower=0.1)
    ax.plot(sub["depth"], clipped,
            marker=mk, linestyle=ls, color=COLORS[ct],
            label=f"{ct} {label_suffix}", linewidth=2.2, markersize=6, zorder=3)
    # highlight depth-0 marker with open circle
    d0 = sub[sub["depth"] == 0]
    if not d0.empty:
        ax.plot(d0["depth"], d0[y_col].clip(lower=0.1),
                marker=mk, color=COLORS[ct], markersize=9,
                markerfacecolor="white", markeredgewidth=2.2, zorder=4)

# ── Panel A: mean & median likes ──────────────────────────────────────────
shade_origin(axes[0, 0])
for ct in ["COVID Fake", "COVID True"]:
    plot_series(axes[0, 0], depth_summary, "mean_likes",   "mean",   ct, solid=True)
    plot_series(axes[0, 0], depth_summary, "median_likes", "median", ct, solid=False)
axes[0, 0].set_yscale("log")
axes[0, 0].set_ylabel("Likes per post (log scale)", fontsize=10)
axes[0, 0].set_title("A. Likes: Means and Medians by Depth", fontsize=11, pad=8)
axes[0, 0].legend(frameon=True, facecolor="white", fontsize=8, ncol=2)
axes[0, 0].grid(True, which="both", alpha=0.25)

# ── Panel B: mean & median retweets ───────────────────────────────────────
shade_origin(axes[0, 1])
for ct in ["COVID Fake", "COVID True"]:
    plot_series(axes[0, 1], depth_summary, "mean_retweets",   "mean",   ct, solid=True)
    plot_series(axes[0, 1], depth_summary, "median_retweets", "median", ct, solid=False)
axes[0, 1].set_yscale("log")
axes[0, 1].set_ylabel("Retweets per post (log scale)", fontsize=10)
axes[0, 1].set_title("B. Retweets: Means and Medians by Depth", fontsize=11, pad=8)
axes[0, 1].legend(frameon=True, facecolor="white", fontsize=8, ncol=2)
axes[0, 1].grid(True, which="both", alpha=0.25)

# ── Panel C: % posts with >= 1 like ───────────────────────────────────────
shade_origin(axes[1, 0])
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct].sort_values("depth")
    axes[1, 0].plot(sub["depth"], sub["pct_has_like"],
                    marker="o", color=COLORS[ct], label=ct, linewidth=2.2, markersize=6, zorder=3)
    d0 = sub[sub["depth"] == 0]
    if not d0.empty:
        axes[1, 0].plot(d0["depth"], d0["pct_has_like"],
                        marker="o", color=COLORS[ct], markersize=9,
                        markerfacecolor="white", markeredgewidth=2.2, zorder=4)
axes[1, 0].set_ylabel("% of posts with ≥ 1 Like", fontsize=10)
axes[1, 0].set_title("C. Share of Posts Receiving ≥ 1 Like", fontsize=11, pad=8)
axes[1, 0].set_ylim(0, 100)
axes[1, 0].legend(frameon=True, facecolor="white", fontsize=9)
axes[1, 0].grid(True, alpha=0.25)

# ── Panel D: % posts with >= 1 retweet ────────────────────────────────────
shade_origin(axes[1, 1])
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct].sort_values("depth")
    axes[1, 1].plot(sub["depth"], sub["pct_has_retweet"],
                    marker="o", color=COLORS[ct], label=ct, linewidth=2.2, markersize=6, zorder=3)
    d0 = sub[sub["depth"] == 0]
    if not d0.empty:
        axes[1, 1].plot(d0["depth"], d0["pct_has_retweet"],
                        marker="o", color=COLORS[ct], markersize=9,
                        markerfacecolor="white", markeredgewidth=2.2, zorder=4)
axes[1, 1].set_ylabel("% of posts with ≥ 1 Retweet", fontsize=10)
axes[1, 1].set_title("D. Share of Posts Receiving ≥ 1 Retweet", fontsize=11, pad=8)
axes[1, 1].set_ylim(0, 100)
axes[1, 1].legend(frameon=True, facecolor="white", fontsize=9)
axes[1, 1].grid(True, alpha=0.25)

# ── Shared x-axis labels with n counts ────────────────────────────────────
x_ticks  = sorted(depth_counts.index.tolist())
x_labels = []
for d in x_ticks:
    n   = depth_counts[d]
    tag = " ★ origin" if d == 0 else ""
    x_labels.append(f"Depth {d}{tag}\n(n={n:,})")

for ax in [axes[1, 0], axes[1, 1]]:
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_xlabel("Cascade Depth", fontsize=10)

# ── Legend patch for origin annotation ────────────────────────────────────
origin_patch = mpatches.Patch(facecolor="#CCCCCC", alpha=0.5, label="Depth 0: origin / seed posts\n(excluded from linguistic analysis)")
fig.legend(handles=[origin_patch], loc="lower center", ncol=1,
           frameon=True, facecolor="white", fontsize=9,
           bbox_to_anchor=(0.5, -0.03))

fig.suptitle(
    "Engagement Across All Depths Including Origin (Depth 0)\n"
    "Likes, Retweets, and Non-Zero Shares — COVID Claims",
    y=1.01, fontsize=13, fontweight="bold"
)
fig.tight_layout()
fig.savefig(ENGAGEMENT_DIR / "5b_engagement_with_origin.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\nSaved: figures/5b_engagement_with_origin.png")

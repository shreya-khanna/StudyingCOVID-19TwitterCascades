from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
ENGAGEMENT_DIR = FIG_DIR / "engagement"
FIG_DIR.mkdir(exist_ok=True)
ENGAGEMENT_DIR.mkdir(exist_ok=True)

propagation = pd.read_csv(
    DATA_DIR / "claim_propagation" / "claim_propagation.csv",
    low_memory=False,
)
covid = propagation[propagation["group"].isin([0, 1])].copy()
covid["depth"] = pd.to_numeric(covid["depth"], errors="coerce")
covid["like_count"] = pd.to_numeric(covid["like_count"], errors="coerce").fillna(0)
covid["retweet_count"] = pd.to_numeric(covid["retweet_count"], errors="coerce").fillna(0)
covid["claim_type"] = covid["group"].map({0: "COVID True", 1: "COVID Fake"})

non_origin = covid[covid["depth"] >= 1].copy()
engagement_by_depth = (
    non_origin.groupby(["depth", "claim_type"])
    .agg(
        mean_likes=("like_count", "mean"),
        median_likes=("like_count", "median"),
        mean_retweets=("retweet_count", "mean"),
        median_retweets=("retweet_count", "median"),
        posts=("tweet_id", "nunique"),
    )
    .reset_index()
)
depth_counts = non_origin.groupby("depth")["tweet_id"].nunique().sort_index()
depth_ticks = depth_counts.index.tolist()
colors = {"COVID Fake": "#e63946", "COVID True": "#1d3557"}

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
metric_specs = {
    "likes": ("mean_likes", "median_likes", "Likes per post"),
    "retweets": ("mean_retweets", "median_retweets", "Retweets per post"),
}

for ax, (metric, (mean_column, median_column, ylabel)) in zip(axes, metric_specs.items()):
    for claim_type, color in colors.items():
        subset = engagement_by_depth[engagement_by_depth["claim_type"] == claim_type]
        ax.plot(
            subset["depth"], subset[mean_column].clip(lower=0.1),
            color=color, linestyle="-", marker="o", linewidth=2.2,
            label=f"{claim_type} mean",
        )
        ax.plot(
            subset["depth"], subset[median_column].clip(lower=0.1),
            color=color, linestyle="--", marker="s", linewidth=2.0,
            label=f"{claim_type} median",
        )
    ax.set_yscale("log")
    ax.set_xticks(depth_ticks)
    ax.set_xticklabels([f"{int(depth)}\n(n={int(depth_counts[depth]):,})" for depth in depth_ticks])
    ax.set_xlabel("Cascade depth; depth 0 excluded")
    ax.set_ylabel(ylabel + " (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

axes[0].set_title("Likes")
axes[1].set_title("Retweets")
fig.suptitle(
    "Engagement beyond the origin: means, medians, and sample sizes",
    y=1.02,
)
fig.tight_layout()
output_path = ENGAGEMENT_DIR / "5_likes_vs_retweets_by_depth.png"
fig.savefig(output_path, dpi=300)
plt.close(fig)
print(f"Saved: {output_path}")
print("Depth counts used for engagement plot:")
print(depth_counts.to_string())

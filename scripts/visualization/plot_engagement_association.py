"""Generate figures for engagement-association analysis."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "offline_intensity_sample.csv"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
COLORS = {"likes": "#D95F02", "retweets": "#1B4F72"}
LABELS = {
    "semantic_change_z": "Semantic change (1 SD)",
    "child_toxicity_z": "Child toxicity (1 SD)",
    "child_negative_emotion_z": "Negative emotion (1 SD)",
}


def prepare():
    df = pd.read_csv(DATA)
    df["is_fake"] = (df["group"] == 1).astype(int)
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").astype(int)
    cols = ["like_count", "retweet_count", "semantic_change", "child_toxicity", "child_negative_emotion"]
    df = df.dropna(subset=["claim_number", "depth", "group"] + cols).copy()
    for c in ["semantic_change", "child_toxicity", "child_negative_emotion"]:
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    df["any_likes"] = (df["like_count"] > 0).astype(int)
    df["any_retweets"] = (df["retweet_count"] > 0).astype(int)
    df["log_likes"] = np.log1p(df["like_count"])
    df["log_retweets"] = np.log1p(df["retweet_count"])
    return df


def formula(outcome):
    return (
        f"{outcome} ~ semantic_change_z + child_toxicity_z + "
        "child_negative_emotion_z + C(depth) + is_fake"
    )


def fit_logit(df, outcome):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.logit(formula(outcome), data=df).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": df["claim_number"]}
        )


def figure_coefficients(df):
    rows = []
    for outcome, label in [("any_likes", "Any likes"), ("any_retweets", "Any retweets")]:
        model = fit_logit(df, outcome)
        for term, term_label in LABELS.items():
            ci = model.conf_int().loc[term]
            rows.append({
                "outcome": label,
                "term": term_label,
                "odds_ratio": np.exp(model.params[term]),
                "lo": np.exp(ci[0]),
                "hi": np.exp(ci[1]),
            })
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y_positions = np.arange(len(LABELS))[::-1]
    offsets = {"Any likes": 0.12, "Any retweets": -0.12}
    for outcome in ["Any likes", "Any retweets"]:
        sub = d[d.outcome == outcome].set_index("term").loc[list(LABELS.values())]
        y = y_positions + offsets[outcome]
        ax.errorbar(
            sub["odds_ratio"], y,
            xerr=[sub["odds_ratio"] - sub["lo"], sub["hi"] - sub["odds_ratio"]],
            fmt="o", capsize=4, lw=2, ms=8, color=COLORS["likes" if outcome == "Any likes" else "retweets"],
            label=outcome,
        )
    ax.axvline(1, color="black", ls="--", lw=1.2)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(list(LABELS.values()))
    ax.set_xlabel("Adjusted odds ratio (95% CI)")
    ax.set_title("Adjusted association with receiving engagement\nN = 6,009 parent–child pairs; 130 claims")
    ax.text(0.02, -0.18, "Odds ratios below 1 indicate lower odds of receiving engagement.\nPredictors are Toxic-BERT / VADER / SBERT-derived; models control for depth and claim authenticity; SEs clustered by claim.", transform=ax.transAxes, fontsize=9)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG / "engagement_adjusted_odds_ratios.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_predicted_probabilities(df):
    grid = pd.DataFrame({
        "semantic_change_z": np.linspace(-2, 2, 100),
        "child_toxicity_z": 0.0,
        "child_negative_emotion_z": 0.0,
        "depth": int(df["depth"].median()),
        "is_fake": 0,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, (outcome, label, color) in zip(
        axes, [("any_likes", "Any likes", COLORS["likes"]), ("any_retweets", "Any retweets", COLORS["retweets"])],
    ):
        model = fit_logit(df, outcome)
        pred = model.get_prediction(grid).summary_frame(alpha=0.05)
        mean = pred["predicted"]
        ci = pred[["ci_lower", "ci_upper"]].to_numpy()
        ax.plot(grid["semantic_change_z"], mean, color=color, lw=2.5)
        ax.fill_between(grid["semantic_change_z"], ci[:, 0], ci[:, 1], color=color, alpha=0.18)
        ax.set_title(label)
        ax.set_xlabel("Parent–child semantic change\n(standard deviations)")
        ax.set_ylim(0, 0.75)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted probability")
    fig.suptitle("Greater semantic change is associated with lower engagement probability\nN = 6,009 parent–child pairs; semantic change: mean = 0.72, SD = 0.16", y=1.02)
    fig.text(0.5, 0.005, "One SD = 0.16 raw semantic-change units. Predictions hold Toxic-BERT toxicity, VADER negativity, depth, and claim type constant; shaded bands are 95% CIs.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(FIG / "engagement_predicted_probability_semantic_change.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_binned_descriptive(df):
    d = df.copy()
    d["semantic_bin"] = pd.qcut(d["semantic_change"], q=10, duplicates="drop")
    rows = []
    for interval, sub in d.groupby("semantic_bin", observed=True):
        rows.append({
            "semantic_change": sub["semantic_change"].mean(),
            "like_probability": sub["any_likes"].mean(),
            "retweet_probability": sub["any_retweets"].mean(),
            "n": len(sub),
        })
    b = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(b.semantic_change, b.like_probability, marker="o", lw=2, color=COLORS["likes"], label="Any likes")
    ax.plot(b.semantic_change, b.retweet_probability, marker="o", lw=2, color=COLORS["retweets"], label="Any retweets")
    ax.set_xlabel("Mean parent–child semantic change in decile")
    ax.set_ylabel("Observed proportion receiving engagement")
    ax.set_title("Descriptive relationship between semantic change and engagement\nN = 6,009 parent–child pairs; Toxic-BERT-based analysis")
    ax.legend(frameon=True)
    ax.text(0.02, -0.17, "Unadjusted decile plot; one SD of semantic change = 0.16 raw units. Not the primary statistical evidence.", transform=ax.transAxes, fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG / "engagement_binned_semantic_change.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = prepare()
    figure_coefficients(data)
    figure_predicted_probabilities(data)
    figure_binned_descriptive(data)
    print("Saved engagement-association figures:")
    for name in [
        "engagement_adjusted_odds_ratios.png",
        "engagement_predicted_probability_semantic_change.png",
        "engagement_binned_semantic_change.png",
    ]:
        print(f"  figures/{name}")

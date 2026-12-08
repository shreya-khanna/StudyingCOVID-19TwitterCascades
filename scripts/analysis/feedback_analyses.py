"""Professor feedback analyses & self-explanatory plots.

Implements:
1. Frequency of cascade structure types (Isolated, Star-Like, Chain-Like, Branching)
   across all 184 COVID claims + relationship with origin node influence (followers,
   origin likes/retweets) and linguistic drift/toxicity.
2. Positive emotion (VADER `pos`) + Negative emotion (`neg`) in controlled & Claim-FE
   engagement models, plus a simple Low-vs-High grouped bar chart replacing OR forest plots.
3. Predicted engagement probability curves across semantic drift, plotted separately
   for Positive-emotion tweets vs. Negative-emotion tweets.

Outputs:
- data/cascade_structure_types.csv
- data/engagement_positive_negative_results.csv
- figures/cascade_structure/structure_type_frequencies_and_influence.png
- figures/engagement/engagement_simple_bars.png
- figures/engagement/predicted_prob_pos_vs_neg_tweets.png
"""
from pathlib import Path
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "offline_intensity_sample.csv"
CASCADE_PATH = ROOT / "data" / "cascade_shape_metrics.csv"
CP_PATH = ROOT / "data" / "claim_propagation" / "claim_propagation.csv"
USER_PATH = ROOT / "data" / "user_information" / "user_information.csv"
VAD_CACHE = ROOT / "data" / "cache" / "vader_scores.pkl"
EMB_CACHE = ROOT / "data" / "cache" / "embeddings_MiniLM.pkl"
TOX_CACHE = ROOT / "data" / "cache" / "toxicity_toxicbert.pkl"

OUT_STRUCT_CSV = ROOT / "data" / "cascade_structure_types.csv"
OUT_POSNEG_CSV = ROOT / "data" / "engagement_positive_negative_results.csv"

FIG_STRUCT = ROOT / "figures" / "cascade_structure" / "structure_type_frequencies_and_influence.png"
FIG_STRUCT_FREQ = ROOT / "figures" / "cascade_structure" / "structure_type_frequencies.png"
FIG_STRUCT_INFL = ROOT / "figures" / "cascade_structure" / "structure_type_origin_followers.png"
FIG_STRUCT_TOX = ROOT / "figures" / "cascade_structure" / "structure_type_toxicity.png"
FIG_BARS = ROOT / "figures" / "engagement" / "engagement_simple_bars.png"
FIG_PROBS = ROOT / "figures" / "engagement" / "predicted_prob_pos_vs_neg_tweets.png"
FIG_DRIFT_BINS = ROOT / "figures" / "engagement" / "engagement_drift_bins_pos_vs_neg.png"
FIG_FOLLOWERS_RQ3 = ROOT / "figures" / "engagement" / "engagement_by_follower_tier.png"
FIG_ORIGIN_DRIFT = ROOT / "figures" / "linguistic_intensity" / "origin_semantic_drift_by_depth.png"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def zscore(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0.0


def classify_structure(row):
    """Mutually exclusive cascade topology classification (4 classes)."""
    if row["max_depth"] == 0 or row["size"] <= 1:
        return "Isolated (Depth 0)"
    if row["max_depth"] == 1 or row["star_ratio"] >= 0.85:
        return "Star-Like (Broadcast)"
    if row["max_breadth"] <= 25:
        return "Narrow Multi-Hop"
    return "Branching (Multi-Hop)"


def run_structure_analysis(cp, users, sample):
    print("=" * 72)
    print("1. CASCADE STRUCTURE TYPES & ORIGIN INFLUENCE")
    print("=" * 72)
    casc = pd.read_csv(CASCADE_PATH)
    casc["structure_type"] = casc.apply(classify_structure, axis=1)

    # Origin post metadata (depth == 0) per claim
    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["like_count"] = pd.to_numeric(cp_covid["like_count"], errors="coerce").fillna(0)
    cp_covid["retweet_count"] = pd.to_numeric(cp_covid["retweet_count"], errors="coerce").fillna(0)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")[["claim_number", "tweet_user", "like_count", "retweet_count", "post_text"]]
        .rename(columns={
            "tweet_user": "origin_user",
            "like_count": "origin_likes",
            "retweet_count": "origin_retweets",
            "post_text": "origin_text",
        })
    )
    users_clean = users.drop_duplicates("user_id")[["user_id", "follower_count", "following_count"]].copy()
    users_clean["follower_count"] = pd.to_numeric(users_clean["follower_count"], errors="coerce")

    merged = casc.merge(origins, on="claim_number", how="left").merge(
        users_clean, left_on="origin_user", right_on="user_id", how="left"
    )

    # Claim-level linguistic averages from scored sample
    claim_ling = (
        sample.groupby("claim_number")
        .agg(
            mean_sem_change=("semantic_change", "mean"),
            mean_toxicity=("child_toxicity", "mean"),
            mean_neg_emotion=("child_negative_emotion", "mean"),
        )
        .reset_index()
    )
    merged = merged.merge(claim_ling, on="claim_number", how="left")
    merged.to_csv(OUT_STRUCT_CSV, index=False)

    order = ["Isolated (Depth 0)", "Star-Like (Broadcast)", "Narrow Multi-Hop", "Branching (Multi-Hop)"]
    print("\nStructure Type Frequencies (all 184 COVID claims):")
    for st in order:
        sub = merged[merged["structure_type"] == st]
        n_fake = int((sub["claim_type"] == "COVID Fake").sum())
        n_true = int((sub["claim_type"] == "COVID True").sum())
        med_fol = sub["follower_count"].median()
        med_olikes = sub["origin_likes"].median()
        med_ort = sub["origin_retweets"].median()
        print(
            f"  {st:<24} n={len(sub):>3} ({len(sub)/len(merged)*100:5.1f}%) | "
            f"Fake={n_fake:>3}, True={n_true:>2} | "
            f"med_origin_followers={med_fol:>10,.0f} | "
            f"med_origin_likes={med_olikes:>7,.0f} | med_origin_RTs={med_ort:>6,.0f}"
        )

    # Statistical comparison: Star-Like vs Branching on origin followers, engagement & tweet features
    star = merged[merged["structure_type"] == "Star-Like (Broadcast)"]
    branch = merged[merged["structure_type"] == "Branching (Multi-Hop)"]
    for col, label in [
        ("follower_count", "Origin Followers"),
        ("origin_likes", "Origin Likes"),
        ("origin_retweets", "Origin Retweets"),
        ("mean_sem_change", "Mean Semantic Drift"),
        ("mean_toxicity", "Mean Toxicity"),
        ("mean_neg_emotion", "Mean Neg Sentiment"),
    ]:
        sv = star[col].dropna()
        bv = branch[col].dropna()
        if len(sv) > 2 and len(bv) > 2:
            u, p = stats.mannwhitneyu(sv, bv, alternative="two-sided")
            print(f"  Star vs Branching [{label:<20}]: Star med={sv.median():,.3f} vs Branch med={bv.median():,.3f} | p={p:.4f}")

    # Spearman correlations of Origin Followers with cascade shape metrics
    print("\nSpearman correlations with Origin Author Followers (all 184 claims):")
    for mcol in ["size", "max_depth", "max_breadth", "structural_virality"]:
        sub_c = merged[["follower_count", mcol]].dropna()
        rho, p_c = stats.spearmanr(sub_c["follower_count"], sub_c[mcol])
        print(f"  Origin Followers vs {mcol:<20}: rho={rho:+.4f}, p={p_c:.4f} (n={len(sub_c)})")

    # Plot 1A (Standalone): Structure Frequencies (3 observed classes)
    FIG_STRUCT_FREQ.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    counts = (
        merged.groupby(["structure_type", "claim_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(order, fill_value=0)
    )
    pct_fake = counts.get("COVID Fake", pd.Series(0, index=order)) / (merged["claim_type"] == "COVID Fake").sum() * 100
    pct_true = counts.get("COVID True", pd.Series(0, index=order)) / (merged["claim_type"] == "COVID True").sum() * 100

    x = np.arange(len(order))
    w = 0.35
    b1 = ax.bar(x - w / 2, pct_fake.values, width=w, color="#C84B4B", label="COVID Fake (n=141)")
    b2 = ax.bar(x + w / 2, pct_true.values, width=w, color="#25344B", label="COVID True (n=43)")
    for rect, cnt in zip(b1, counts.get("COVID Fake", pd.Series(0, index=order)).values):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.0, f"{rect.get_height():.0f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8.5)
    for rect, cnt in zip(b2, counts.get("COVID True", pd.Series(0, index=order)).values):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.0, f"{rect.get_height():.0f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Isolated\n(Depth 0)", "Star-Like\n(Broadcast)", "Narrow\nMulti-Hop", "Branching\n(Multi-Hop)"], fontsize=9.5)
    ax.set_ylabel("Share of Claims (%)")
    ax.set_ylim(0, max(pct_fake.max(), pct_true.max()) + 14)
    ax.set_title("Frequency of Cascade Structure Types (N=184 COVID Claims)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(FIG_STRUCT_FREQ, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_STRUCT_FREQ}")

    # Plot 1B (Standalone): Simple Linear Bar Chart of Median Origin Followers (excl. n=1)
    non_empty = ["Isolated (Depth 0)", "Star-Like (Broadcast)", "Branching (Multi-Hop)"]
    short_labels = {"Isolated (Depth 0)": "Isolated\n(Depth 0)", "Star-Like (Broadcast)": "Star-Like\n(Broadcast)", "Branching (Multi-Hop)": "Branching\n(Multi-Hop)"}
    med_k = [merged[merged["structure_type"] == st]["follower_count"].median() / 1000.0 for st in non_empty]
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    bar_colors = ["#94A3B8", "#3B82F6", "#10B981"]
    bars = ax.bar([short_labels[st] for st in non_empty], med_k, width=0.50, color=bar_colors)
    for rect, val in zip(bars, med_k):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 15, f"{val:,.0f}K", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Median Origin Author Followers (Thousands)")
    ax.set_ylim(0, max(med_k) * 1.18)
    ax.set_title("Origin Author Influence by Cascade Structure\n(Branching vs. Star-Like: p = 0.043)")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(FIG_STRUCT_INFL, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_STRUCT_INFL}")

    # Plot 1C (Standalone): Toxicity across Isolated (origin), Star-Like & Branching (replies)
    with open(TOX_CACHE, "rb") as f:
        tox_cache = pickle.load(f)
    iso_texts = [str(t) for t in merged.loc[merged["structure_type"] == "Isolated (Depth 0)", "origin_text"].fillna("") if str(t) and str(t) not in tox_cache]
    if iso_texts:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
        mdl = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
        mdl.eval()
        labels = [mdl.config.id2label[i] for i in range(mdl.config.num_labels)]
        for i in range(0, len(iso_texts), 32):
            batch = iso_texts[i:i+32]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                probs = torch.sigmoid(mdl(**enc).logits).numpy()
            for t, p in zip(batch, probs):
                tox_cache[t] = dict(zip(labels, p.tolist()))
    merged["origin_toxicity"] = [
        float(tox_cache.get(str(t), {}).get("toxicity", tox_cache.get(str(t), {}).get("toxic", np.nan)))
        for t in merged["origin_text"].fillna("")
    ]
    merged["plot_toxicity"] = np.where(
        merged["structure_type"] == "Isolated (Depth 0)",
        merged["origin_toxicity"],
        merged["mean_toxicity"],
    )

    tox_cats = ["Isolated (Depth 0)", "Star-Like (Broadcast)", "Branching (Multi-Hop)"]
    med_tox = [merged[merged["structure_type"] == st]["plot_toxicity"].median() for st in tox_cats]
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    bars = ax.bar(
        ["Isolated\n(Origin Only)", "Star-Like\n(Replies)", "Branching\n(Replies)"],
        med_tox,
        width=0.48,
        color=["#94A3B8", "#3B82F6", "#10B981"],
    )
    for rect, val in zip(bars, med_tox):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Median Claim-Level Toxicity (Toxic-BERT)")
    ax.set_ylim(0, max(med_tox) * 1.22)
    ax.set_title("Toxicity by Cascade Structure (Excl. Narrow Multi-Hop n=1)\n(Branching vs. Star-Like: p = 0.017)")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(FIG_STRUCT_TOX, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_STRUCT_TOX} (Isolated med={med_tox[0]:.3f}, Star med={med_tox[1]:.3f}, Branch med={med_tox[2]:.3f})")


def run_pos_neg_engagement(sample, cp, users):
    print("\n" + "=" * 72)
    print("2. POSITIVE vs NEGATIVE EMOTION & SIMPLE ENGAGEMENT PLOTS")
    print("=" * 72)

    with open(VAD_CACHE, "rb") as f:
        vad_cache = pickle.load(f)

    sample = sample.copy()
    sample["child_positive_emotion"] = [
        float(vad_cache.get(str(t), {}).get("pos", np.nan)) for t in sample["child_text"].fillna("")
    ]

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")[["claim_number", "create_dt"]]
        .rename(columns={"create_dt": "origin_dt"})
    )
    child_meta = cp_covid[["tweet_id", "claim_number", "tweet_user", "create_dt"]].drop_duplicates("tweet_id")
    users_clean = users.drop_duplicates("user_id")[["user_id", "follower_count", "following_count", "creation_date"]].copy()
    users_clean["user_created_dt"] = pd.to_datetime(users_clean["creation_date"], errors="coerce", utc=True)

    df = (
        sample.merge(child_meta, on=["tweet_id", "claim_number"], how="left")
        .merge(origins, on="claim_number", how="left")
        .merge(users_clean, left_on="tweet_user", right_on="user_id", how="left")
    )
    df["hours_since_origin"] = ((df["create_dt"] - df["origin_dt"]).dt.total_seconds() / 3600.0).clip(lower=0.0)
    df["acct_age_years"] = ((df["create_dt"] - df["user_created_dt"]).dt.total_seconds() / (3600.0 * 24 * 365.25)).clip(lower=0.0)
    df["log_followers"] = np.log1p(pd.to_numeric(df["follower_count"], errors="coerce").clip(lower=0.0))
    df["log_ff_ratio"] = np.log1p(
        pd.to_numeric(df["following_count"], errors="coerce").clip(lower=0.0)
        / (pd.to_numeric(df["follower_count"], errors="coerce").clip(lower=0.0) + 1.0)
    )
    df["log_hours_since_origin"] = np.log1p(df["hours_since_origin"])
    df["is_fake"] = (df["group"] == 1).astype(int)
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").astype(int)

    req = [
        "claim_number", "depth", "is_fake", "like_count", "retweet_count",
        "semantic_change", "child_toxicity", "child_negative_emotion", "child_positive_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years",
    ]
    df_c = df.dropna(subset=req).copy()
    for col in [
        "semantic_change", "child_toxicity", "child_negative_emotion", "child_positive_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years",
    ]:
        df_c[col + "_z"] = zscore(df_c[col])

    # Run Claim-FE models including child_positive_emotion_z
    rhs = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + child_positive_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + acct_age_years_z + "
        "C(depth) + C(claim_number) + "
        "is_fake:semantic_change_z + is_fake:child_toxicity_z + "
        "is_fake:child_negative_emotion_z + is_fake:child_positive_emotion_z"
    )
    terms = [
        "semantic_change_z", "child_toxicity_z", "child_negative_emotion_z", "child_positive_emotion_z",
        "is_fake:semantic_change_z", "is_fake:child_toxicity_z",
        "is_fake:child_negative_emotion_z", "is_fake:child_positive_emotion_z",
    ]
    rows = []
    for outcome in ["likes", "retweets"]:
        raw = "like_count" if outcome == "likes" else "retweet_count"
        df_c["any_" + outcome] = (df_c[raw] > 0).astype(int)
        df_c["log_" + outcome] = np.log1p(df_c[raw])
        pos = df_c[df_c[raw] > 0].copy()
        for part, sub, target in [("any_lpm_fe", df_c, "any_" + outcome), ("positive_volume_fe", pos, "log_" + outcome)]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdl = smf.ols(f"{target} ~ {rhs}", data=sub).fit(
                    cov_type="cluster", cov_kwds={"groups": sub["claim_number"]}
                )
            print(f"\n[{outcome.upper()} | {part} | +ve & -ve Emotion]")
            for t in terms:
                p = float(mdl.pvalues[t])
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
                print(f"  {t:<34} coef={mdl.params[t]:+.4f} p={p:.4g} {sig}")
                rows.append({
                    "outcome": outcome, "part": part, "term": t,
                    "coef": float(mdl.params[t]), "cluster_se": float(mdl.bse[t]),
                    "p_value": p, "n": int(mdl.nobs),
                })
    pd.DataFrame(rows).to_csv(OUT_POSNEG_CSV, index=False)
    print(f"\nSaved pos+neg results -> {OUT_POSNEG_CSV}")

    # Plot 2: Simple Self-Explanatory Grouped Bar Chart (Low vs High Feature -> % Engaged)
    features = [
        ("semantic_change", "Semantic\nDivergence"),
        ("child_toxicity", "Overt\nToxicity"),
        ("child_negative_emotion", "Negative\nEmotion"),
        ("child_positive_emotion", "Positive\nEmotion"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, (raw_col, title_lbl) in zip(axes, [("like_count", "A. % of Posts Receiving Likes"), ("retweet_count", "B. % of Posts Receiving Retweets")]):
        low_vals, high_vals = [], []
        for fcol, _ in features:
            med = df_c[fcol].median()
            # Handle zero-inflated features cleanly: 0 vs >0 if median == 0
            if med == 0:
                low_mask = df_c[fcol] == 0
                high_mask = df_c[fcol] > 0
            else:
                low_mask = df_c[fcol] <= df_c[fcol].quantile(0.25)
                high_mask = df_c[fcol] >= df_c[fcol].quantile(0.75)
            low_vals.append((df_c.loc[low_mask, raw_col] > 0).mean() * 100)
            high_vals.append((df_c.loc[high_mask, raw_col] > 0).mean() * 100)

        x = np.arange(len(features))
        w = 0.35
        b1 = ax.bar(x - w / 2, low_vals, width=w, color="#94A3B8", label="Low (Bottom 25% / Zero)")
        b2 = ax.bar(x + w / 2, high_vals, width=w, color="#1D4ED8", label="High (Top 25% / Non-Zero)")
        for rect in list(b1) + list(b2):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in features], fontsize=9.5)
        ax.set_ylabel("Posts with Engagement (%)")
        ax.set_ylim(0, max(low_vals + high_vals) + 10)
        ax.set_title(title_lbl)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Engagement Rate by Linguistic Feature Level (Simple Low vs. High Comparison)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_BARS, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved simple bar chart -> {FIG_BARS}")

    # Plot 3: Predicted Probability vs Semantic Drift separately for +ve vs -ve tweets
    pos_tweets = df_c[df_c["child_positive_emotion"] > df_c["child_negative_emotion"]].copy()
    neg_tweets = df_c[df_c["child_negative_emotion"] > df_c["child_positive_emotion"]].copy()
    print(f"\nEmotion subgroups -> Positive tweets (pos > neg): {len(pos_tweets):,} | Negative tweets (neg > pos): {len(neg_tweets):,}")

    grid_z = np.linspace(-2.0, 2.0, 50)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, outcome, title_lbl in [
        (axes[0], "likes", "A. Predicted Probability of Any Likes"),
        (axes[1], "retweets", "B. Predicted Probability of Any Retweets"),
    ]:
        raw = "like_count" if outcome == "likes" else "retweet_count"
        for sub, lbl, color in [
            (pos_tweets, f"Positive-Emotion Tweets (n={len(pos_tweets):,})", "#059669"),
            (neg_tweets, f"Negative-Emotion Tweets (n={len(neg_tweets):,})", "#DC2626"),
        ]:
            sub = sub.copy()
            sub["any_y"] = (sub[raw] > 0).astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                logit_m = smf.logit(
                    "any_y ~ semantic_change_z + child_toxicity_z + log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + is_fake",
                    data=sub,
                ).fit(disp=False)
            pred_df = pd.DataFrame({
                "semantic_change_z": grid_z,
                "child_toxicity_z": 0.0,
                "log_followers_z": 0.0,
                "log_ff_ratio_z": 0.0,
                "log_hours_since_origin_z": 0.0,
                "is_fake": sub["is_fake"].mean(),
            })
            pred = logit_m.get_prediction(pred_df).summary_frame(alpha=0.05)
            ax.plot(grid_z, pred["predicted"], color=color, linewidth=2.2, label=lbl)
            ax.fill_between(grid_z, pred["ci_lower"], pred["ci_upper"], color=color, alpha=0.15)
        ax.set_xlabel("Semantic Divergence from Parent (Standard Deviations)")
        ax.set_title(title_lbl)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)
    axes[0].set_ylabel("Predicted Probability of Engagement")
    axes[0].set_ylim(0, 0.8)
    fig.suptitle("Predicted Engagement Across Semantic Divergence: Positive vs. Negative Tweets", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_PROBS, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved pos-vs-neg predicted probability plot -> {FIG_PROBS}")

    # Plot 4: Simple 3-bin (Low / Medium / High Drift) bar chart, no SDs or logit
    df_c["drift_bin"] = pd.qcut(df_c["semantic_change"], q=3, labels=["Low Divergence", "Medium Divergence", "High Divergence"])
    bin_order = ["Low Divergence", "Medium Divergence", "High Divergence"]
    pos_sub = df_c[df_c["child_positive_emotion"] > df_c["child_negative_emotion"]]
    neg_sub = df_c[df_c["child_negative_emotion"] > df_c["child_positive_emotion"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=False)
    for ax, raw_col, title_lbl in [
        (axes[0], "like_count", "A. % of Posts Receiving Likes"),
        (axes[1], "retweet_count", "B. % of Posts Receiving Retweets"),
    ]:
        p_vals = [(pos_sub[pos_sub["drift_bin"] == b][raw_col] > 0).mean() * 100 for b in bin_order]
        n_vals = [(neg_sub[neg_sub["drift_bin"] == b][raw_col] > 0).mean() * 100 for b in bin_order]
        x = np.arange(len(bin_order))
        w = 0.35
        b1 = ax.bar(x - w / 2, p_vals, width=w, color="#059669", label=f"Positive Tweets (n={len(pos_sub):,})")
        b2 = ax.bar(x + w / 2, n_vals, width=w, color="#DC2626", label=f"Negative Tweets (n={len(neg_sub):,})")
        for rect in list(b1) + list(b2):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(bin_order, fontsize=9.5)
        ax.set_ylabel("Posts with Engagement (%)")
        ax.set_ylim(0, max(p_vals + n_vals) + 10)
        ax.set_title(title_lbl)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Engagement Rate by Semantic Divergence Level: Positive vs. Negative Tweets", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DRIFT_BINS, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved simple 3-bin drift bar chart -> {FIG_DRIFT_BINS}")

    # Plot 5: RQ3 Engagement by Author Follower Tier & Semantic Drift (no log scale)
    df_c["follower_tier"] = pd.cut(
        df_c["follower_count"],
        bins=[-1, 1000, 10000, float("inf")],
        labels=["Small (<1K)", "Medium (1K-10K)", "Large (>10K)"],
    )
    tier_order = ["Small (<1K)", "Medium (1K-10K)", "Large (>10K)"]
    med_drift = df_c["semantic_change"].median()
    low_d = df_c[df_c["semantic_change"] <= med_drift]
    high_d = df_c[df_c["semantic_change"] > med_drift]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for ax, raw_col, title_lbl in [
        (axes[0], "like_count", "A. % of Posts Receiving Likes"),
        (axes[1], "retweet_count", "B. % of Posts Receiving Retweets"),
    ]:
        l_vals = [(low_d[low_d["follower_tier"] == t][raw_col] > 0).mean() * 100 for t in tier_order]
        h_vals = [(high_d[high_d["follower_tier"] == t][raw_col] > 0).mean() * 100 for t in tier_order]
        x = np.arange(len(tier_order))
        w = 0.35
        b1 = ax.bar(x - w / 2, l_vals, width=w, color="#1D4ED8", label="Low Semantic Divergence")
        b2 = ax.bar(x + w / 2, h_vals, width=w, color="#94A3B8", label="High Semantic Divergence")
        for rect in list(b1) + list(b2):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.0, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(tier_order, fontsize=9.5)
        ax.set_ylabel("Posts with Engagement (%)")
        ax.set_ylim(0, max(l_vals + h_vals) + 12)
        ax.set_title(title_lbl)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Engagement by Author Follower Count & Semantic Divergence (N=5,956)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_FOLLOWERS_RQ3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RQ3 follower-tier chart -> {FIG_FOLLOWERS_RQ3}")


def run_rq1_drift_plot(sample, cp):
    """Plot origin-to-child and parent-to-child semantic drift across depths 1-6."""
    with open(EMB_CACHE, "rb") as f:
        emb_cache = pickle.load(f)

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    cp_covid["tweet_id_int"] = pd.to_numeric(cp_covid["tweet_id"], errors="coerce")
    cp_covid["parent_id_int"] = pd.to_numeric(cp_covid["parent_id"], errors="coerce").fillna(0).astype(int)
    parent_map = dict(zip(cp_covid["tweet_id_int"], cp_covid["parent_id_int"]))
    text_map = dict(zip(cp_covid["tweet_id_int"], cp_covid["post_text"].fillna("").astype(str)))

    def find_root(tid):
        cur = tid
        for _ in range(15):
            pid = parent_map.get(cur, 0)
            if pid == 0 or pid not in parent_map:
                return cur
            cur = pid
        return cur

    df = sample.copy()
    df["origin_text"] = [text_map.get(find_root(int(tid)), "") for tid in df["tweet_id"]]
    df["child_text"] = df["child_text"].fillna("").astype(str)

    missing = [t for t in set(df["origin_text"]).union(set(df["child_text"])) if t and t not in emb_cache]
    if missing:
        from sentence_transformers import SentenceTransformer
        mdl = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = mdl.encode(missing, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        for t, v in zip(missing, vecs):
            emb_cache[t] = v

    orig_drift = []
    for o_txt, c_txt in zip(df["origin_text"], df["child_text"]):
        oe, ce = emb_cache.get(o_txt), emb_cache.get(c_txt)
        if oe is not None and ce is not None:
            oe_n = oe / (np.linalg.norm(oe) + 1e-12)
            ce_n = ce / (np.linalg.norm(ce) + 1e-12)
            orig_drift.append(float(1.0 - np.dot(oe_n, ce_n)))
        else:
            orig_drift.append(np.nan)
    df["origin_semantic_drift"] = orig_drift

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    for ax, col, title_lbl in [
        (axes[0], "origin_semantic_drift", "A. Semantic Divergence from Origin Tweet (Depth 0)"),
        (axes[1], "semantic_change", "B. Semantic Divergence from Immediate Parent"),
    ]:
        for ctype, color, marker in [("COVID Fake", "#DC2626", "o"), ("COVID True", "#25344B", "s")]:
            sub = df[df["claim_type"] == ctype]
            # Claim-level mean at each depth so CIs reflect claim-level variation
            c_means = sub.groupby(["depth", "claim_number"])[col].mean().reset_index()
            stats_d = (
                c_means.groupby("depth")[col]
                .agg(mean="mean", sem=lambda s: s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0, n="count")
                .reset_index()
            )
            ax.plot(stats_d["depth"], stats_d["mean"], color=color, marker=marker, linewidth=2.0, label=ctype)
            ax.fill_between(
                stats_d["depth"],
                stats_d["mean"] - 1.96 * stats_d["sem"],
                stats_d["mean"] + 1.96 * stats_d["sem"],
                color=color,
                alpha=0.16,
            )
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.set_xlabel("Cascade Depth (Hops from Origin)")
        ax.set_title(title_lbl)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Semantic Divergence (1 - Cosine Similarity)")
    axes[0].set_ylim(0.55, 0.96)
    fig.suptitle("Linguistic Semantic Divergence Across Cascade Depths 1-6 (95% Claim-Level CIs; Depth 6 = 3 Claims)", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    FIG_ORIGIN_DRIFT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ORIGIN_DRIFT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RQ1 semantic drift plot -> {FIG_ORIGIN_DRIFT}")


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    cp = pd.read_csv(CP_PATH, low_memory=False)
    users = pd.read_csv(USER_PATH, low_memory=False)
    run_structure_analysis(cp, users, sample)
    run_pos_neg_engagement(sample, cp, users)
    run_rq1_drift_plot(sample, cp)


if __name__ == "__main__":
    main()

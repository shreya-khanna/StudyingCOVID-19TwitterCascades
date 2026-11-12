import os
import pickle
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# -----------------------------------------------------------------------------
# 0. Setup & Config
# -----------------------------------------------------------------------------
ROOT = Path(r"c:\Users\khann\CSAI1\ProjectsJMD\SocComp")
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
INTENSITY_DIR = FIG_DIR / "linguistic_intensity"
ENGAGEMENT_DIR = FIG_DIR / "engagement"
CACHE_DIR = DATA_DIR / "cache"
FIG_DIR.mkdir(exist_ok=True)
INTENSITY_DIR.mkdir(exist_ok=True)
ENGAGEMENT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

FULL_RUN = os.getenv("OFFLINE_FULL_RUN", "0") == "1"
MAX_DEEP_CLAIMS = int(os.getenv("OFFLINE_MAX_DEEP_CLAIMS", "5"))
MAX_SHALLOW_CLAIMS = int(os.getenv("OFFLINE_MAX_SHALLOW_CLAIMS", "5"))
MAX_PAIRS_PER_CLAIM = int(os.getenv("OFFLINE_MAX_PAIRS_PER_CLAIM", "400"))


def load_cache(filename):
    path = CACHE_DIR / filename
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_cache(filename, values):
    path = CACHE_DIR / filename
    with path.open("wb") as handle:
        pickle.dump(values, handle, protocol=pickle.HIGHEST_PROTOCOL)


if FULL_RUN:
    print("--> Full run enabled.")
else:
    print(
        "--> Reproducible sample enabled: "
        f"{MAX_DEEP_CLAIMS} deep + {MAX_SHALLOW_CLAIMS} shallow claims, "
        f"up to {MAX_PAIRS_PER_CLAIM} pairs per claim."
    )

# Set clean aesthetic styling for plots
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
    "figure.dpi": 300,
})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--> Using device: {device}")

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------
print("--> Loading FibVID claim propagation data...")
prop_path = DATA_DIR / "claim_propagation" / "claim_propagation.csv"
df_prop = pd.read_csv(prop_path, low_memory=False)

# Focus on COVID claims (group 0: COVID true, group 1: COVID fake)
covid_df = df_prop[df_prop["group"].isin([0, 1])].copy()
covid_df["depth"] = pd.to_numeric(covid_df["depth"], errors="coerce").fillna(0).astype(int)
covid_df["like_count"] = pd.to_numeric(covid_df["like_count"], errors="coerce").fillna(0)
covid_df["retweet_count"] = pd.to_numeric(covid_df["retweet_count"], errors="coerce").fillna(0)
comment_candidates = ["comment_count", "comments", "reply_count", "replies"]
comment_column = next(
    (column for column in comment_candidates if column in covid_df.columns),
    None,
)
if comment_column is None:
    covid_df["comment_count"] = 0.0
    print("Comment/reply count is not available; engagement excludes comments.")
else:
    covid_df["comment_count"] = pd.to_numeric(
        covid_df[comment_column], errors="coerce"
    ).fillna(0)
    print(f"Using {comment_column!r} as the comment/reply count.")
covid_df["engagement"] = (
    covid_df["like_count"]
    + 3.0 * covid_df["retweet_count"]
    + 2.0 * covid_df["comment_count"]
)
covid_df["claim_type"] = covid_df["group"].map({0: "COVID True", 1: "COVID Fake"})

print(f"Total COVID posts loaded: {len(covid_df):,}")

# Build parent-child propagation pairs across COVID cascades
print("--> Extracting parent-child cascade pairs...")
pairs = []
for claim_num, cdf in covid_df.groupby("claim_number"):
    by_id = {int(row["tweet_id"]): row for _, row in cdf.dropna(subset=["tweet_id"]).iterrows()}
    origin_rows = cdf.sort_values(["depth", "create_date"], na_position="last")
    origin = origin_rows.iloc[0]
    origin_id = int(origin["tweet_id"])
    origin_text = str(origin["post_text"]) if pd.notna(origin["post_text"]) else ""
    for _, child in cdf.iterrows():
        pid = child["parent_id"]
        if pd.isna(pid) or int(pid) == 0:
            continue
        pid = int(pid)
        if pid not in by_id:
            continue
        parent = by_id[pid]
        p_text = str(parent["post_text"]) if pd.notna(parent["post_text"]) else ""
        c_text = str(child["post_text"]) if pd.notna(child["post_text"]) else ""
        
        if len(p_text.strip()) > 3 and len(c_text.strip()) > 3:
            pairs.append({
                "claim_number": claim_num,
                "group": child["group"],
                "claim_type": child["claim_type"],
                "depth": child["depth"],
                "parent_id": pid,
                "tweet_id": int(child["tweet_id"]),
                "like_count": child["like_count"],
                "retweet_count": child["retweet_count"],
                "comment_count": child["comment_count"],
                "engagement": child["engagement"],
                "parent_text": p_text,
                "child_text": c_text,
                "origin_id": origin_id,
                "origin_text": origin_text,
            })

pairs_df = pd.DataFrame(pairs)
print(f"Total parent-child propagation pairs: {len(pairs_df):,}")

# Select claims deterministically, keeping deep and shallow cascades represented.
claim_summary = (
    pairs_df.groupby("claim_number")
    .agg(max_depth=("depth", "max"), pair_count=("tweet_id", "size"))
    .reset_index()
)
if FULL_RUN:
    sampled_claims = claim_summary["claim_number"].tolist()
else:
    deep_claims = (
        claim_summary[claim_summary["max_depth"] >= 4]
        .sort_values(["max_depth", "pair_count", "claim_number"], ascending=[False, False, True])
        .head(MAX_DEEP_CLAIMS)["claim_number"]
        .tolist()
    )
    shallow_claims = (
        claim_summary[claim_summary["max_depth"] < 4]
        .sort_values(["max_depth", "pair_count", "claim_number"], ascending=[True, False, True])
        .head(MAX_SHALLOW_CLAIMS)["claim_number"]
        .tolist()
    )
    sampled_claims = deep_claims + shallow_claims

working_pairs = pairs_df[pairs_df["claim_number"].isin(sampled_claims)].copy()
if not FULL_RUN:
    def stratified_pair_sample(claim_pairs):
        depth_groups = claim_pairs["depth"].nunique()
        pairs_per_depth = max(1, MAX_PAIRS_PER_CLAIM // depth_groups)
        sampled = (
            claim_pairs.sort_values(["depth", "tweet_id"])
            .groupby("depth", group_keys=False)
            .head(pairs_per_depth)
        )
        return sampled.sort_values(["depth", "tweet_id"]).head(MAX_PAIRS_PER_CLAIM)

    working_pairs = (
        working_pairs.groupby("claim_number", group_keys=False)
        .apply(stratified_pair_sample, include_groups=True)
        .reset_index(drop=True)
    )
working_pairs = working_pairs.reset_index(drop=True)
print(f"Working universe for offline scoring: {len(working_pairs):,} pairs across {len(sampled_claims)} claims.")

# Compare each post with every other post in its cascade, not only its parent.
cascade_engagement = (
    covid_df.groupby("claim_number")["engagement"]
    .agg(
        cascade_mean_engagement="mean",
        cascade_median_engagement="median",
        cascade_max_engagement="max",
    )
    .reset_index()
)
working_pairs = working_pairs.merge(cascade_engagement, on="claim_number", how="left")
working_pairs["engagement_vs_cascade_mean"] = (
    working_pairs["engagement"]
    / working_pairs["cascade_mean_engagement"].replace(0, np.nan)
).fillna(0)
working_pairs["engagement_rank_in_cascade"] = working_pairs.groupby("claim_number")[
    "engagement"
].rank(pct=True)

# -----------------------------------------------------------------------------
# 2. Local Models Inference (Sentence-BERT + Toxic-BERT + Emotion/VADER)
# -----------------------------------------------------------------------------
unique_texts = list(
    set(working_pairs["parent_text"].unique())
    | set(working_pairs["child_text"].unique())
    | set(working_pairs["origin_text"].unique())
)
print(f"Unique texts to score: {len(unique_texts):,}")

# B. Sentence-BERT for Semantic Drift
embedding_cache = load_cache("embeddings_all-MiniLM-L6-v2.pkl")
missing_embeddings = [text for text in unique_texts if text not in embedding_cache]
if missing_embeddings:
    print(
        "--> [1/3] Generating dense sentence embeddings for "
        f"{len(missing_embeddings):,} uncached texts..."
    )
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    new_embeddings = embed_model.encode(
        missing_embeddings,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embedding_cache.update(
        {text: embedding for text, embedding in zip(missing_embeddings, new_embeddings)}
    )
    save_cache("embeddings_all-MiniLM-L6-v2.pkl", embedding_cache)
else:
    print("--> [1/3] Reusing cached Sentence-BERT embeddings.")
emb_map = {text: embedding_cache[text] for text in unique_texts}

# C. Toxic-BERT for 6 Harm Dimensions
CATEGORIES = ["toxicity", "severe_toxic", "profanity", "violence", "harassment", "hate"]
tox_map = load_cache("toxicity_unitary-toxic-bert.pkl")
missing_toxicity = [text for text in unique_texts if text not in tox_map]
if missing_toxicity:
    print(
        "--> [2/3] Scoring toxicity categories for "
        f"{len(missing_toxicity):,} uncached texts..."
    )
    toxic_model_name = "unitary/toxic-bert"
    tok = AutoTokenizer.from_pretrained(toxic_model_name)
    tmodel = AutoModelForSequenceClassification.from_pretrained(toxic_model_name).to(device)
    tmodel.eval()
    batch_size = 64
    for i in range(0, len(missing_toxicity), batch_size):
        batch = missing_toxicity[i : i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            probs = torch.sigmoid(tmodel(**inputs).logits).cpu().numpy()
        for text, prob in zip(batch, probs):
            tox_map[text] = {
                "toxicity": float(prob[0]),
                "severe_toxic": float(prob[1]),
                "profanity": float(prob[2]),
                "violence": float(prob[3]),
                "harassment": float(prob[4]),
                "hate": float(prob[5]),
            }
    save_cache("toxicity_unitary-toxic-bert.pkl", tox_map)
else:
    print("--> [2/3] Reusing cached Toxic-BERT scores.")

# D. VADER for Emotional Negativity & Hostility
vader_map = load_cache("vader_scores.pkl")
missing_vader = [text for text in unique_texts if text not in vader_map]
if missing_vader:
    print(
        "--> [3/3] Scoring VADER sentiment for "
        f"{len(missing_vader):,} uncached texts..."
    )
    sia = SentimentIntensityAnalyzer()
    vader_map.update({text: sia.polarity_scores(text) for text in missing_vader})
    save_cache("vader_scores.pkl", vader_map)
else:
    print("--> [3/3] Reusing cached VADER scores.")

# -----------------------------------------------------------------------------
# 3. Compute Metrics (Slide 12 Math)
# -----------------------------------------------------------------------------
print("--> Calculating Slide 12 metrics: Semantic Change, Harm Delta, and Intensity...")
sem_changes = []
tox_deltas = []
child_tox = []
child_harass = []
child_hate = []
child_violence = []
child_neg_emotion = []
origin_sem_changes = []
origin_tox_deltas = []

for _, r in working_pairs.iterrows():
    pt = r["parent_text"]
    ct = r["child_text"]
    
    # Cosine Similarity
    p_emb = emb_map[pt]
    c_emb = emb_map[ct]
    cos_sim = float(np.dot(p_emb, c_emb))
    sem_change = max(0.0, min(1.0, 1.0 - cos_sim))
    sem_changes.append(sem_change)
    
    # Toxicity delta across categories
    p_tox = tox_map[pt]
    c_tox = tox_map[ct]
    delta = sum(abs(c_tox[c] - p_tox[c]) for c in CATEGORIES)
    tox_deltas.append(delta)
    
    child_tox.append(c_tox["toxicity"])
    child_harass.append(c_tox["harassment"])
    child_hate.append(c_tox["hate"])
    child_violence.append(c_tox["violence"])
    child_neg_emotion.append(vader_map[ct]["neg"])

    origin_text = r["origin_text"]
    origin_emb = emb_map[origin_text]
    origin_sem_changes.append(
        max(0.0, min(1.0, 1.0 - float(np.dot(origin_emb, c_emb))))
    )
    origin_tox = tox_map[origin_text]
    origin_tox_deltas.append(
        sum(abs(c_tox[c] - origin_tox[c]) for c in CATEGORIES)
    )

working_pairs["semantic_change"] = sem_changes
working_pairs["toxicity_delta"] = tox_deltas
working_pairs["child_toxicity"] = child_tox
working_pairs["child_harassment"] = child_harass
working_pairs["child_hate"] = child_hate
working_pairs["child_violence"] = child_violence
working_pairs["child_negative_emotion"] = child_neg_emotion
working_pairs["origin_semantic_change"] = origin_sem_changes
working_pairs["origin_toxicity_delta"] = origin_tox_deltas

# Min-Max Normalize toxicity_delta across dataset (Slide 12 Step 3)
lo, hi = working_pairs["toxicity_delta"].min(), working_pairs["toxicity_delta"].max()
working_pairs["toxicity_delta_norm"] = (working_pairs["toxicity_delta"] - lo) / (hi - lo) if hi > lo else 0.0

# Final Intensity (Slide 12 Step 4)
working_pairs["intensity"] = 0.5 * working_pairs["semantic_change"] + 0.5 * working_pairs["toxicity_delta_norm"]

# Save results
out_csv = DATA_DIR / "offline_intensity_results.csv"
working_pairs.to_csv(out_csv, index=False)
print(f"--> Saved processed results to: {out_csv}")

# -----------------------------------------------------------------------------
# 4. Generate Publication-Quality Plots
# -----------------------------------------------------------------------------
print("--> Generating plots for presentation...")

# PLOT 1: Depth vs Toxicity & Negative Emotion (Escalation Profile)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
depth_stats = working_pairs.groupby(["depth", "claim_type"]).agg(
    mean_tox=("child_toxicity", "mean"),
    mean_neg=("child_negative_emotion", "mean"),
    mean_harass=("child_harassment", "mean"),
    pairs=("tweet_id", "count")
).reset_index()

palette = {"COVID Fake": "#e63946", "COVID True": "#1d3557"}

# 1A: Toxicity by Depth
sns.lineplot(
    data=depth_stats, x="depth", y="mean_tox", hue="claim_type",
    marker="o", linewidth=2.5, markersize=8, palette=palette, ax=axes[0]
)
axes[0].set_xticks(sorted(working_pairs["depth"].unique()))
axes[0].set_title("Content Toxicity Escalation by Cascade Depth", pad=12)
axes[0].set_xlabel("Cascade Depth (Hops from Origin)")
axes[0].set_ylabel("Mean Toxic-BERT Probability")
axes[0].set_ylim(0, max(0.15, depth_stats["mean_tox"].max() * 1.3))

# 1B: Negative Emotion by Depth
sns.lineplot(
    data=depth_stats, x="depth", y="mean_neg", hue="claim_type",
    marker="s", linewidth=2.5, markersize=8, palette=palette, ax=axes[1]
)
axes[1].set_xticks(sorted(working_pairs["depth"].unique()))
axes[1].set_title("Emotional Negativity & Hostility by Cascade Depth", pad=12)
axes[1].set_xlabel("Cascade Depth (Hops from Origin)")
axes[1].set_ylabel("Mean Negative Emotion Score")
axes[1].set_ylim(0, max(0.2, depth_stats["mean_neg"].max() * 1.3))

for ax in axes:
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "1_depth_vs_toxicity_emotion.png")
plt.close(fig)

# PLOT 2: Cascade Intensity by Hop Distance (Slide 12 Metric)
fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(
    data=working_pairs, x="depth", y="intensity", hue="claim_type",
    marker="o", linewidth=2.5, markersize=8, palette=palette, ax=ax,
    errorbar=("ci", 95)
)
ax.set_xticks(sorted(working_pairs["depth"].unique()))
ax.set_title("Slide 12 Composite Cascade Intensity by Hop Distance", pad=12)
ax.set_xlabel("Cascade Depth (Hops from Origin)")
ax.set_ylabel("Intensity (0.5×Semantic Drift + 0.5×ΔToxicity)")
ax.set_ylim(0, 0.6)
ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "2_cascade_intensity_by_depth.png")
plt.close(fig)

# PLOT 3: Harm Categories across shallow, middle, and deep hops
fig, ax = plt.subplots(figsize=(9, 5))
working_pairs["depth_tier"] = working_pairs["depth"].apply(
    lambda d: "Shallow (Depths 1-2)" if d in [1, 2] else ("Deep (Depths 4-6)" if d >= 4 else "Mid (Depth 3)")
)
tier_df = working_pairs[working_pairs["depth_tier"].isin(["Shallow (Depths 1-2)", "Mid (Depth 3)", "Deep (Depths 4-6)"])]
harm_summary = tier_df.groupby(["depth_tier", "claim_type"]).agg(
    Toxicity=("child_toxicity", "mean"),
    Harassment=("child_harassment", "mean"),
    Hate=("child_hate", "mean"),
    Violence=("child_violence", "mean"),
    Negativity=("child_negative_emotion", "mean"),
).reset_index().melt(id_vars=["depth_tier", "claim_type"], var_name="Harm Category", value_name="Score")

sns.barplot(
    data=harm_summary, x="Harm Category", y="Score", hue="depth_tier",
    hue_order=["Shallow (Depths 1-2)", "Mid (Depth 3)", "Deep (Depths 4-6)"],
    palette=["#457b9d", "#f4a261", "#e63946"], ax=ax
)
ax.set_title("Harm Dimensions across Cascade Hops", pad=12)
ax.set_ylabel("Mean Intensity Score")
ax.set_xlabel("Linguistic / Harm Dimension")
ax.legend(title="Cascade Tier", frameon=True, facecolor="white")
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "3_harm_dimensions_breakdown.png")
plt.close(fig)

# PLOT 4: Intensity vs Engagement (Testing the Primary RQ)
fig, ax = plt.subplots(figsize=(8, 5))
plot_sample = working_pairs.sample(n=min(1500, len(working_pairs)), random_state=42)
sns.regplot(
    data=plot_sample, x="intensity", y="engagement",
    scatter_kws={"alpha": 0.25, "color": "#2a9d8f", "s": 20},
    line_kws={"color": "#e76f51", "linewidth": 2.5},
    ax=ax
)
ax.set_yscale("symlog", linthresh=1)
ax.set_title("Primary RQ: Does Cascade Intensity Predict Engagement?", pad=12)
ax.set_xlabel("Cascade Intensity Metric (Slide 12)")
engagement_label = "Likes + 3×Retweets"
if comment_column is not None:
    engagement_label += " + 2×Comments"
ax.set_ylabel(f"Total Engagement [{engagement_label}] (Symlog scale)")
fig.tight_layout()
fig.savefig(ENGAGEMENT_DIR / "4_intensity_vs_engagement_regression.png")
plt.close(fig)

# PLOT 5: Robust engagement comparison beyond the origin
non_origin = covid_df[covid_df["depth"] >= 1].copy()
full_engagement_by_depth = (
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
metric_colors = {"COVID Fake": "#e63946", "COVID True": "#1d3557"}
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)

for ax, mean_column, median_column, ylabel, title in [
    (axes[0], "mean_likes", "median_likes", "Likes per post (log scale)", "Likes"),
    (axes[1], "mean_retweets", "median_retweets", "Retweets per post (log scale)", "Retweets"),
]:
    for claim_type, color in metric_colors.items():
        subset = full_engagement_by_depth[
            full_engagement_by_depth["claim_type"] == claim_type
        ]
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
    ax.set_xticklabels(
        [f"{int(depth)}\n(n={int(depth_counts[depth]):,})" for depth in depth_ticks]
    )
    ax.set_xlabel("Cascade depth; depth 0 excluded")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

fig.suptitle("Engagement beyond the origin: means, medians, and sample sizes", y=1.02)
fig.tight_layout()
fig.savefig(ENGAGEMENT_DIR / "5_likes_vs_retweets_by_depth.png")
plt.close(fig)

print("--> All 5 publication-quality figures successfully created in:", FIG_DIR)

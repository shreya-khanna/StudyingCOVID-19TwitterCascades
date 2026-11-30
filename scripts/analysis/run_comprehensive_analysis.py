import os
import re
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import networkx as nx

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# -----------------------------------------------------------------------------
# 0. Setup & Config
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
INTENSITY_DIR = FIG_DIR / "linguistic_intensity"
ENGAGEMENT_DIR = FIG_DIR / "engagement"
CASCADE_DIR = FIG_DIR / "cascade_structure"
CACHE_DIR = DATA_DIR / "cache"

FIG_DIR.mkdir(exist_ok=True)
INTENSITY_DIR.mkdir(exist_ok=True)
ENGAGEMENT_DIR.mkdir(exist_ok=True)
CASCADE_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Styling
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})

COLORS = {
    "COVID Fake": "#e63946",
    "COVID True": "#1d3557",
    "Baseline": "#6c757d",
    "Accent": "#2a9d8f",
}

print("=" * 80)
print("COMPREHENSIVE RESEARCH PIPELINE: MISINFORMATION CASCADE DYNAMICS")
print("=" * 80)

# -----------------------------------------------------------------------------
# 1. Load FibVID Propagation Data
# -----------------------------------------------------------------------------
print("\n--> [Step 0] Loading FibVID claim propagation data...")
prop_path = DATA_DIR / "claim_propagation" / "claim_propagation.csv"
df_prop = pd.read_csv(prop_path, low_memory=False)

covid = df_prop[df_prop["group"].isin([0, 1])].copy()
covid["depth"] = pd.to_numeric(covid["depth"], errors="coerce").fillna(0).astype(int)
covid["like_count"] = pd.to_numeric(covid["like_count"], errors="coerce").fillna(0)
covid["retweet_count"] = pd.to_numeric(covid["retweet_count"], errors="coerce").fillna(0)
covid["has_like"] = (covid["like_count"] > 0).astype(int)
covid["has_retweet"] = (covid["retweet_count"] > 0).astype(int)
covid["claim_type"] = covid["group"].map({0: "COVID True", 1: "COVID Fake"})

print(f"Loaded {len(covid):,} COVID posts across {covid['claim_number'].nunique()} unique claims.")
print(f"Depth counts:\n{covid['depth'].value_counts().sort_index().to_dict()}")

# -----------------------------------------------------------------------------
# 2. Step 1: Engagement by Depth Analysis (Likes & Retweets side-by-side)
# -----------------------------------------------------------------------------
print("\n--> [Step 1] Engagement Analysis (Means, Medians, Share > 0, n per depth)...")
non_origin = covid[covid["depth"] >= 1].copy()

depth_summary = (
    non_origin.groupby(["depth", "claim_type"])
    .agg(
        n=("tweet_id", "count"),
        mean_likes=("like_count", "mean"),
        median_likes=("like_count", "median"),
        pct_has_like=("has_like", lambda x: x.mean() * 100),
        mean_retweets=("retweet_count", "mean"),
        median_retweets=("retweet_count", "median"),
        pct_has_retweet=("has_retweet", lambda x: x.mean() * 100),
    )
    .reset_index()
)

depth_counts = non_origin.groupby("depth")["tweet_id"].count().sort_index()
depth_ticks = depth_counts.index.tolist()

# Correlation with and without Depth 0
corr_results = {}
for metric in ["like_count", "retweet_count"]:
    # With depth 0
    r_all, p_all = stats.spearmanr(covid["depth"], covid[metric])
    p_corr_all, _ = stats.pearsonr(covid["depth"], covid[metric])
    # Without depth 0
    r_no0, p_no0 = stats.spearmanr(non_origin["depth"], non_origin[metric])
    p_corr_no0, _ = stats.pearsonr(non_origin["depth"], non_origin[metric])
    corr_results[metric] = {
        "pearson_with_d0": p_corr_all,
        "spearman_with_d0": r_all,
        "pearson_without_d0": p_corr_no0,
        "spearman_without_d0": r_no0,
    }

print("Correlation Results:")
for metric, stats_dict in corr_results.items():
    print(f"  {metric}:")
    print(f"    With Depth 0:    Pearson r = {stats_dict['pearson_with_d0']:.4f}, Spearman rho = {stats_dict['spearman_with_d0']:.4f}")
    print(f"    Without Depth 0: Pearson r = {stats_dict['pearson_without_d0']:.4f}, Spearman rho = {stats_dict['spearman_without_d0']:.4f}")

# Plot Figure 5: Likes & Retweets Side-by-Side (Means, Medians, Share > 0)
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)

# Top Left: Mean & Median Likes
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct]
    axes[0, 0].plot(sub["depth"], sub["mean_likes"].clip(lower=0.1), marker="o", color=COLORS[ct], label=f"{ct} mean", linewidth=2.2)
    axes[0, 0].plot(sub["depth"], sub["median_likes"].clip(lower=0.1), marker="s", linestyle="--", color=COLORS[ct], label=f"{ct} median", linewidth=1.8)
axes[0, 0].set_yscale("log")
axes[0, 0].set_ylabel("Likes per post (log scale)")
axes[0, 0].set_title("A. Likes: Means and Medians by Depth", pad=10)
axes[0, 0].legend(frameon=True, facecolor="white", fontsize=9)
axes[0, 0].grid(True, which="both", alpha=0.25)

# Top Right: Mean & Median Retweets
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct]
    axes[0, 1].plot(sub["depth"], sub["mean_retweets"].clip(lower=0.1), marker="o", color=COLORS[ct], label=f"{ct} mean", linewidth=2.2)
    axes[0, 1].plot(sub["depth"], sub["median_retweets"].clip(lower=0.1), marker="s", linestyle="--", color=COLORS[ct], label=f"{ct} median", linewidth=1.8)
axes[0, 1].set_yscale("log")
axes[0, 1].set_ylabel("Retweets per post (log scale)")
axes[0, 1].set_title("B. Retweets: Means and Medians by Depth", pad=10)
axes[0, 1].legend(frameon=True, facecolor="white", fontsize=9)
axes[0, 1].grid(True, which="both", alpha=0.25)

# Bottom Left: Share of posts with >= 1 Like
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct]
    axes[1, 0].plot(sub["depth"], sub["pct_has_like"], marker="o", color=COLORS[ct], label=f"{ct}", linewidth=2.2)
axes[1, 0].set_ylabel("% of posts with >= 1 Like")
axes[1, 0].set_title("C. Share of Posts Receiving >= 1 Like", pad=10)
axes[1, 0].set_ylim(0, 100)
axes[1, 0].legend(frameon=True, facecolor="white", fontsize=9)
axes[1, 0].grid(True, alpha=0.25)

# Bottom Right: Share of posts with >= 1 Retweet
for ct in ["COVID Fake", "COVID True"]:
    sub = depth_summary[depth_summary["claim_type"] == ct]
    axes[1, 1].plot(sub["depth"], sub["pct_has_retweet"], marker="o", color=COLORS[ct], label=f"{ct}", linewidth=2.2)
axes[1, 1].set_ylabel("% of posts with >= 1 Retweet")
axes[1, 1].set_title("D. Share of Posts Receiving >= 1 Retweet", pad=10)
axes[1, 1].set_ylim(0, 100)
axes[1, 1].legend(frameon=True, facecolor="white", fontsize=9)
axes[1, 1].grid(True, alpha=0.25)

for ax in [axes[1, 0], axes[1, 1]]:
    ax.set_xticks(depth_ticks)
    ax.set_xticklabels([f"Depth {d}\n(n={depth_counts[d]:,})" for d in depth_ticks])
    ax.set_xlabel("Cascade Depth (Origin excluded)")

fig.suptitle("Engagement Beyond the Origin: Likes, Retweets, and Non-Zero Shares across Depths 1–6", y=0.99, fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(ENGAGEMENT_DIR / "5_likes_vs_retweets_by_depth.png")
plt.close(fig)
print("Saved: figures/engagement/5_likes_vs_retweets_by_depth.png")

# -----------------------------------------------------------------------------
# 3. Extract Stratified Parent-Child Pairs Across All Depths 1–6
# -----------------------------------------------------------------------------
print("\n--> [Step 2] Extracting Parent-Child Cascade Pairs...")
pairs_raw = []
for claim_num, cdf in covid.groupby("claim_number"):
    by_id = {int(r["tweet_id"]): r for _, r in cdf.dropna(subset=["tweet_id"]).iterrows()}
    for _, child in cdf.iterrows():
        pid = child["parent_id"]
        if pd.isna(pid) or int(pid) == 0:
            continue
        pid = int(pid)
        if pid in by_id:
            parent = by_id[pid]
            p_text = str(parent["post_text"]) if pd.notna(parent["post_text"]) else ""
            c_text = str(child["post_text"]) if pd.notna(child["post_text"]) else ""
            if len(p_text.strip()) > 3 and len(c_text.strip()) > 3:
                pairs_raw.append({
                    "claim_number": claim_num,
                    "group": child["group"],
                    "claim_type": child["claim_type"],
                    "depth": child["depth"],
                    "tweet_id": int(child["tweet_id"]),
                    "parent_id": pid,
                    "like_count": child["like_count"],
                    "retweet_count": child["retweet_count"],
                    "parent_text": p_text,
                    "child_text": c_text,
                })
all_pairs = pd.DataFrame(pairs_raw)
print(f"Total available pairs across dataset: {len(all_pairs):,} across {all_pairs['claim_number'].nunique()} claims.")

# Stratified sampling to ensure balanced depths 1-6 across all claims
# Take all depth 6 (409), 800 depth 5, 1000 depth 4, 1200 depth 3, 1200 depth 2, 1400 depth 1
depth_sample_targets = {1: 1400, 2: 1200, 3: 1200, 4: 1000, 5: 800, 6: 409}
sampled_dfs = []
for d, target in depth_sample_targets.items():
    d_df = all_pairs[all_pairs["depth"] == d]
    if len(d_df) <= target:
        sampled_dfs.append(d_df)
    else:
        # Sample directly stratified across claims or balanced
        sampled_dfs.append(d_df.sample(n=target, random_state=42))

sample_pairs = pd.concat(sampled_dfs).reset_index(drop=True)
print(f"Final stratified sample: {len(sample_pairs):,} pairs across {sample_pairs['claim_number'].nunique()} claims.")
print(f"Sample depth distribution:\n{sample_pairs['depth'].value_counts().sort_index().to_dict()}")

# -----------------------------------------------------------------------------
# 4. Local Model Scoring: Sentence-BERT, Toxic-BERT, VADER
# -----------------------------------------------------------------------------
print("\n--> [Step 3] Scoring texts with Sentence-BERT, Toxic-BERT, and VADER...")
unique_texts = list(set(sample_pairs["parent_text"].unique()) | set(sample_pairs["child_text"].unique()))
print(f"Total unique texts to evaluate: {len(unique_texts):,}")

# Load Caches
def get_cache(fname):
    p = CACHE_DIR / fname
    if p.exists():
        with p.open("rb") as f:
            return pickle.load(f)
    return {}

def put_cache(fname, data):
    with (CACHE_DIR / fname).open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

emb_cache = get_cache("embeddings_MiniLM.pkl")
tox_cache = get_cache("toxicity_toxicbert.pkl")
vader_cache = get_cache("vader_scores.pkl")

# 1. Sentence-BERT
missing_emb = [t for t in unique_texts if t not in emb_cache]
if missing_emb:
    print(f"  Encoding {len(missing_emb):,} texts with Sentence-BERT...")
    sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embs = sbert.encode(missing_emb, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    emb_cache.update({t: e for t, e in zip(missing_emb, embs)})
    put_cache("embeddings_MiniLM.pkl", emb_cache)

# 2. Toxic-BERT (6 categories)
CATEGORIES = ["toxicity", "severe_toxic", "profanity", "violence", "harassment", "hate"]
missing_tox = [t for t in unique_texts if t not in tox_cache]
if missing_tox:
    print(f"  Scoring {len(missing_tox):,} texts with Toxic-BERT...")
    tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
    tmodel = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
    tmodel.eval()
    batch_size = 64
    for i in range(0, len(missing_tox), batch_size):
        batch = missing_tox[i : i + batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            probs = torch.sigmoid(tmodel(**inputs).logits).numpy()
        for t, prob in zip(batch, probs):
            tox_cache[t] = {c: float(prob[idx]) for idx, c in enumerate(CATEGORIES)}
    put_cache("toxicity_toxicbert.pkl", tox_cache)

# 3. VADER Sentiment
missing_vader = [t for t in unique_texts if t not in vader_cache]
if missing_vader:
    print(f"  Scoring {len(missing_vader):,} texts with VADER...")
    sia = SentimentIntensityAnalyzer()
    vader_cache.update({t: sia.polarity_scores(t) for t in missing_vader})
    put_cache("vader_scores.pkl", vader_cache)

print("Text scoring complete!")

# -----------------------------------------------------------------------------
# 5. Compute Signed Intensity, Semantic Similarity, Harm Dimensions
# -----------------------------------------------------------------------------
print("\n--> [Step 4] Computing Signed Toxicity Delta and Continuous Metrics...")

sem_sims = []
sem_changes = []
child_tox = []
parent_tox = []
signed_deltas = []
abs_deltas = []
child_harass = []
child_hate = []
child_violence = []
child_profanity = []
child_neg = []
parent_neg = []
signed_neg_deltas = []

for _, r in sample_pairs.iterrows():
    pt = r["parent_text"]
    ct = r["child_text"]

    pe = emb_cache[pt]
    ce = emb_cache[ct]
    sim = float(np.dot(pe, ce))
    sem_sims.append(sim)
    sem_changes.append(max(0.0, min(1.0, 1.0 - sim)))

    ptox = tox_cache[pt]
    ctox = tox_cache[ct]

    child_tox.append(ctox["toxicity"])
    parent_tox.append(ptox["toxicity"])
    signed_deltas.append(ctox["toxicity"] - ptox["toxicity"])
    abs_deltas.append(sum(abs(ctox[c] - ptox[c]) for c in CATEGORIES))

    child_harass.append(ctox["harassment"])
    child_hate.append(ctox["hate"])
    child_violence.append(ctox["violence"])
    child_profanity.append(ctox["profanity"])

    pv = vader_cache[pt]["neg"]
    cv = vader_cache[ct]["neg"]
    child_neg.append(cv)
    parent_neg.append(pv)
    signed_neg_deltas.append(cv - pv)

sample_pairs["cosine_similarity"] = sem_sims
sample_pairs["semantic_change"] = sem_changes
sample_pairs["child_toxicity"] = child_tox
sample_pairs["parent_toxicity"] = parent_tox
sample_pairs["signed_toxicity_delta"] = signed_deltas
sample_pairs["abs_toxicity_delta"] = abs_deltas
sample_pairs["child_harassment"] = child_harass
sample_pairs["child_hate"] = child_hate
sample_pairs["child_violence"] = child_violence
sample_pairs["child_profanity"] = child_profanity
sample_pairs["child_negative_emotion"] = child_neg
sample_pairs["parent_negative_emotion"] = parent_neg
sample_pairs["signed_neg_delta"] = signed_neg_deltas

# Check old flat composite vs semantic change
lo, hi = sample_pairs["abs_toxicity_delta"].min(), sample_pairs["abs_toxicity_delta"].max()
sample_pairs["abs_delta_norm"] = (sample_pairs["abs_toxicity_delta"] - lo) / (hi - lo) if hi > lo else 0.0
sample_pairs["old_composite_intensity"] = 0.5 * sample_pairs["semantic_change"] + 0.5 * sample_pairs["abs_delta_norm"]

sample_pairs.to_csv(DATA_DIR / "offline_intensity_sample.csv", index=False)
print("Saved updated sample dataset to: data/offline_intensity_sample.csv")

# Print diagnostic summary across continuous depths
print("\nContinuous Depth Summary (Depths 1–6):")
diag = sample_pairs.groupby("depth").agg(
    n=("tweet_id", "count"),
    mean_cosine_sim=("cosine_similarity", "mean"),
    mean_semantic_change=("semantic_change", "mean"),
    mean_signed_delta=("signed_toxicity_delta", "mean"),
    mean_child_tox=("child_toxicity", "mean"),
    mean_parent_tox=("parent_toxicity", "mean"),
    mean_old_composite=("old_composite_intensity", "mean"),
).round(4)
print(diag.to_string())

# -----------------------------------------------------------------------------
# 6. Step 5 Baseline Analysis: Parent-Child vs Within-Claim vs Cross-Claim
# -----------------------------------------------------------------------------
print("\n--> [Step 5] Computing Similarity Baseline (Mutation vs Conversational Dynamics)...")

within_sims = []
cross_sims = []

for claim_num, cdf in sample_pairs.groupby("claim_number"):
    if len(cdf) < 5:
        continue
    c_texts = cdf["child_text"].tolist()
    shuffled = random.Random(42).sample(c_texts, len(c_texts))
    for t1, t2 in zip(c_texts, shuffled):
        if t1 != t2:
            s = float(np.dot(emb_cache[t1], emb_cache[t2]))
            within_sims.append(s)

# Cross claim
all_children = sample_pairs["child_text"].tolist()
shuffled_all = random.Random(42).sample(all_children, len(all_children))
for i in range(len(sample_pairs)):
    if sample_pairs.iloc[i]["claim_number"] != sample_pairs.iloc[(i + 500) % len(sample_pairs)]["claim_number"]:
        t1 = sample_pairs.iloc[i]["child_text"]
        t2 = sample_pairs.iloc[(i + 500) % len(sample_pairs)]["child_text"]
        cross_sims.append(float(np.dot(emb_cache[t1], emb_cache[t2])))

baseline_df = pd.DataFrame([
    {"Type": "Parent-Child (Observed)", "Cosine_Similarity": s} for s in sample_pairs["cosine_similarity"]
] + [
    {"Type": "Within-Claim Random Pair", "Cosine_Similarity": s} for s in within_sims
] + [
    {"Type": "Cross-Claim Random Pair", "Cosine_Similarity": s} for s in cross_sims
])

print("\nSimilarity Comparison:")
print(baseline_df.groupby("Type")["Cosine_Similarity"].agg(["count", "mean", "median", "std"]).round(4))

# Plot Figure 7: Similarity Mutation Baseline
fig, ax = plt.subplots(figsize=(8, 5))
palette_sim = ["#1d3557", "#457b9d", "#adb5bd"]
sns.boxplot(
    data=baseline_df, x="Type", y="Cosine_Similarity",
    palette=palette_sim, width=0.45, ax=ax, showmeans=True,
    meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "white"}
)
ax.set_title("Semantic Similarity Baseline: Parent-Child vs. Null Pair Distributions", pad=12, fontweight="bold")
ax.set_ylabel("Sentence-BERT Cosine Similarity")
ax.set_xlabel("Comparison Type")
ax.set_ylim(-0.1, 1.0)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "7_similarity_mutation_baseline.png")
plt.close(fig)
print("Saved: figures/linguistic_intensity/7_similarity_mutation_baseline.png")

# -----------------------------------------------------------------------------
# 7. Clustered Standard Errors & Regressions
# -----------------------------------------------------------------------------
print("\n--> [Step 6] Running Clustered Regressions (Toxicity -> Engagement within depth)...")

sample_pairs["log_likes"] = np.log1p(sample_pairs["like_count"])
sample_pairs["log_retweets"] = np.log1p(sample_pairs["retweet_count"])
sample_pairs["is_fake"] = (sample_pairs["group"] == 1).astype(int)

# Clustered OLS for Signed Toxicity Delta across depths
mod_delta = smf.ols("signed_toxicity_delta ~ depth + is_fake", data=sample_pairs).fit(
    cov_type="cluster", cov_kwds={"groups": sample_pairs["claim_number"]}
)
print("\nModel 1: Signed Toxicity Delta ~ Depth + Is_Fake (Clustered by Claim):")
print(mod_delta.summary().tables[1])

# Clustered OLS: Child Toxicity -> Likes Controlling for Depth
mod_likes = smf.ols("log_likes ~ child_toxicity + C(depth) + is_fake", data=sample_pairs).fit(
    cov_type="cluster", cov_kwds={"groups": sample_pairs["claim_number"]}
)
print("\nModel 2: Log(Likes + 1) ~ Child Toxicity + Depth FE + Is_Fake (Clustered by Claim):")
print(mod_likes.summary().tables[1])

# Clustered OLS: Child Toxicity -> Retweets Controlling for Depth
mod_rts = smf.ols("log_retweets ~ child_toxicity + C(depth) + is_fake", data=sample_pairs).fit(
    cov_type="cluster", cov_kwds={"groups": sample_pairs["claim_number"]}
)
print("\nModel 3: Log(Retweets + 1) ~ Child Toxicity + Depth FE + Is_Fake (Clustered by Claim):")
print(mod_rts.summary().tables[1])

# Clustered OLS: Signed Toxicity Delta -> Likes Controlling for Depth
mod_delta_likes = smf.ols("log_likes ~ signed_toxicity_delta + C(depth) + is_fake", data=sample_pairs).fit(
    cov_type="cluster", cov_kwds={"groups": sample_pairs["claim_number"]}
)
print("\nModel 4: Log(Likes + 1) ~ Signed Toxicity Delta + Depth FE + Is_Fake (Clustered by Claim):")
print(mod_delta_likes.summary().tables[1])

# -----------------------------------------------------------------------------
# 8. Re-generate / Update Figures with Clean Aesthetics
# -----------------------------------------------------------------------------
print("\n--> [Step 7] Generating Publication-Quality Figures...")

# PLOT 1: Depth vs Toxicity & Negative Emotion (Escalation Profile on depths 1-6)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
depth_stats = sample_pairs.groupby(["depth", "claim_type"]).agg(
    mean_tox=("child_toxicity", "mean"),
    mean_neg=("child_negative_emotion", "mean"),
    pairs=("tweet_id", "count")
).reset_index()

sns.lineplot(
    data=sample_pairs, x="depth", y="child_toxicity", hue="claim_type",
    marker="o", linewidth=2.5, markersize=8, palette=COLORS, ax=axes[0],
    errorbar=("ci", 95)
)
axes[0].set_xticks(range(1, 7))
axes[0].set_title("A. Content Hostility / Toxicity Across Cascade Depths 1–6", pad=12)
axes[0].set_xlabel("Cascade Depth (Hops from Origin)")
axes[0].set_ylabel("Toxic-BERT Probability (95% CI clustered)")
axes[0].set_ylim(0, 0.35)

sns.lineplot(
    data=sample_pairs, x="depth", y="child_negative_emotion", hue="claim_type",
    marker="s", linewidth=2.5, markersize=8, palette=COLORS, ax=axes[1],
    errorbar=("ci", 95)
)
axes[1].set_xticks(range(1, 7))
axes[1].set_title("B. Emotional Hostility & Negativity Across Cascade Depths 1–6", pad=12)
axes[1].set_xlabel("Cascade Depth (Hops from Origin)")
axes[1].set_ylabel("VADER Negative Emotion (95% CI clustered)")
axes[1].set_ylim(0, 0.35)

for ax in axes:
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "1_depth_vs_toxicity_emotion.png")
plt.close(fig)
print("Saved: figures/linguistic_intensity/1_depth_vs_toxicity_emotion.png")

# PLOT 2: Signed Toxicity Delta by Depth (Replaces old flat composite)
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.lineplot(
    data=sample_pairs, x="depth", y="signed_toxicity_delta", hue="claim_type",
    marker="o", linewidth=2.5, markersize=8, palette=COLORS, ax=ax,
    errorbar=("ci", 95)
)
ax.axhline(0, color="black", linestyle=":", alpha=0.6, linewidth=1.2, label="Zero Delta (No Escalation)")
ax.set_xticks(range(1, 7))
ax.set_title("Signed Escalation Metric: Toxicity Delta (Child − Parent) Across Depths 1–6", pad=12, fontweight="bold")
ax.set_xlabel("Cascade Depth (Hops from Origin)")
ax.set_ylabel("Signed Toxicity Delta [Tox(Child) − Tox(Parent)]")
ax.set_ylim(-0.1, 0.3)
ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "2_cascade_intensity_by_depth.png")
plt.close(fig)
print("Saved: figures/linguistic_intensity/2_cascade_intensity_by_depth.png")

# PLOT 3: Harm Dimensions Across Continuous Depths 1–6 (No arbitrary tiers, no stray line)
fig, ax = plt.subplots(figsize=(11, 5.5))
harm_cols = {
    "child_toxicity": "Toxicity",
    "child_harassment": "Harassment",
    "child_hate": "Hate Speech",
    "child_violence": "Violence",
    "child_negative_emotion": "Negative Emotion",
}
harm_df = sample_pairs.melt(
    id_vars=["depth", "claim_type"],
    value_vars=list(harm_cols.keys()),
    var_name="Harm_Variable",
    value_name="Score"
)
harm_df["Harm Dimension"] = harm_df["Harm_Variable"].map(harm_cols)

sns.lineplot(
    data=harm_df, x="depth", y="Score", hue="Harm Dimension",
    marker="o", linewidth=2.2, markersize=6, palette="Set2", ax=ax,
    errorbar=None
)
ax.set_xticks(range(1, 7))
ax.set_title("Multi-Dimensional Harm & Hostility Profiles Across Cascade Depths 1–6", pad=12, fontweight="bold")
ax.set_xlabel("Cascade Depth (Hops from Origin)")
ax.set_ylabel("Mean Linguistic / Moderation Score")
ax.set_ylim(0, 0.3)
ax.legend(title="Harm Dimension", frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(INTENSITY_DIR / "3_harm_dimensions_breakdown.png")
plt.close(fig)
print("Saved: figures/linguistic_intensity/3_harm_dimensions_breakdown.png")

# PLOT 4: Toxicity vs Engagement Regression within Depth
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 4A: Likes vs Child Toxicity
sns.regplot(
    data=sample_pairs, x="child_toxicity", y="like_count",
    scatter_kws={"alpha": 0.2, "color": "#2a9d8f", "s": 20},
    line_kws={"color": "#e76f51", "linewidth": 2.2, "label": "Regression Fit"},
    ax=axes[0]
)
axes[0].set_yscale("symlog", linthresh=1)
axes[0].set_title("A. Likes vs. Content Hostility / Toxicity", pad=12)
axes[0].set_xlabel("Child Toxic-BERT Score")
axes[0].set_ylabel("Likes per post (Symlog scale)")
axes[0].legend(frameon=True, facecolor="white")

# 4B: Retweets vs Child Toxicity
sns.regplot(
    data=sample_pairs, x="child_toxicity", y="retweet_count",
    scatter_kws={"alpha": 0.2, "color": "#1d3557", "s": 20},
    line_kws={"color": "#e76f51", "linewidth": 2.2, "label": "Regression Fit"},
    ax=axes[1]
)
axes[1].set_yscale("symlog", linthresh=1)
axes[1].set_title("B. Retweets vs. Content Hostility / Toxicity", pad=12)
axes[1].set_xlabel("Child Toxic-BERT Score")
axes[1].set_ylabel("Retweets per post (Symlog scale)")
axes[1].legend(frameon=True, facecolor="white")

fig.suptitle("Primary RQ: Does Hostility Predict Downstream Engagement Within Cascades?", y=1.01, fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(ENGAGEMENT_DIR / "4_intensity_vs_engagement_regression.png")
plt.close(fig)
print("Saved: figures/engagement/4_intensity_vs_engagement_regression.png")

# -----------------------------------------------------------------------------
# 9. Step 4 Cascade Shape Analysis (Leskovec et al. Metrics)
# -----------------------------------------------------------------------------
print("\n--> [Step 8] Computing Leskovec Cascade-Shape Statistics...")

cascade_metrics = []
for claim_num, cdf in covid.groupby("claim_number"):
    group = cdf["group"].iloc[0]
    ct = "COVID True" if group == 0 else "COVID Fake"
    n_nodes = len(cdf)
    max_d = cdf["depth"].max()
    depth_counts = cdf["depth"].value_counts()
    max_breadth = depth_counts.max()
    breadth_d1 = depth_counts.get(1, 0)
    non_origin = n_nodes - depth_counts.get(0, 0)
    star_ratio = (breadth_d1 / non_origin) if non_origin > 0 else 1.0

    G = nx.DiGraph()
    for _, row in cdf.iterrows():
        tid = row["tweet_id"]
        pid = row["parent_id"]
        if pd.notna(tid):
            G.add_node(int(tid))
            if pd.notna(pid) and int(pid) != 0:
                G.add_edge(int(pid), int(tid))

    UG = G.to_undirected()
    if UG.number_of_nodes() > 1:
        if UG.number_of_nodes() <= 1000:
            paths = dict(nx.all_pairs_shortest_path_length(UG))
            total_dist = sum(sum(d.values()) for d in paths.values())
            pairs_count = sum(len(d) - 1 for d in paths.values())
            virality = (total_dist / pairs_count) if pairs_count > 0 else 0.0
        else:
            nodes = list(UG.nodes())
            sample_nodes = random.Random(42).sample(nodes, min(200, len(nodes)))
            total_dist = 0
            pairs_count = 0
            for sn in sample_nodes:
                spl = nx.single_source_shortest_path_length(UG, sn)
                total_dist += sum(spl.values())
                pairs_count += len(spl) - 1
            virality = (total_dist / pairs_count) if pairs_count > 0 else 0.0
    else:
        virality = 0.0

    cascade_metrics.append({
        "claim_number": claim_num,
        "claim_type": ct,
        "size": n_nodes,
        "max_depth": max_d,
        "max_breadth": max_breadth,
        "star_ratio": star_ratio,
        "structural_virality": virality,
    })

cascade_df = pd.DataFrame(cascade_metrics)
cascade_df.to_csv(DATA_DIR / "cascade_shape_metrics.csv", index=False)
print("Cascade shape metrics saved to: data/cascade_shape_metrics.csv")

print("\nLeskovec Cascade-Shape Statistics (Summary Table):")
shape_summary = cascade_df.groupby("claim_type").agg({
    "size": ["count", "mean", "median"],
    "max_depth": ["mean", "median", "max"],
    "max_breadth": ["mean", "median"],
    "star_ratio": ["mean", "median"],
    "structural_virality": ["mean", "median"],
}).round(3)
print(shape_summary.to_string())

# Two-sample tests (Fake vs True)
print("\nHypothesis Tests (COVID Fake vs COVID True Cascades):")
for col in ["size", "max_depth", "star_ratio", "structural_virality"]:
    val_fake = cascade_df[cascade_df["claim_type"] == "COVID Fake"][col].dropna()
    val_true = cascade_df[cascade_df["claim_type"] == "COVID True"][col].dropna()
    u_stat, u_pval = stats.mannwhitneyu(val_fake, val_true, alternative="two-sided")
    t_stat, t_pval = stats.ttest_ind(val_fake, val_true, equal_var=False)
    print(f"  {col}: Mann-Whitney p = {u_pval:.4e}, Welch t-test p = {t_pval:.4e}")

# PLOT 6: Cascade Shape Statistics (Leskovec comparison)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 6A: Max Depth Distribution
sns.histplot(
    data=cascade_df, x="max_depth", hue="claim_type",
    multiple="dodge", discrete=True, palette=COLORS, shrink=0.8, ax=axes[0, 0]
)
axes[0, 0].set_title("A. Maximum Cascade Depth", pad=10)
axes[0, 0].set_xlabel("Maximum Depth Reached")
axes[0, 0].set_ylabel("Number of Claims")

# 6B: Structural Virality
sns.boxplot(
    data=cascade_df, x="claim_type", y="structural_virality",
    palette=COLORS, width=0.45, ax=axes[0, 1]
)
axes[0, 1].set_title("B. Structural Virality (Average Distance)", pad=10)
axes[0, 1].set_ylabel("Structural Virality v(T)")
axes[0, 1].set_xlabel("Claim Authenticity")

# 6C: Star-Ratio (Broadcast vs Multi-generational)
sns.boxplot(
    data=cascade_df, x="claim_type", y="star_ratio",
    palette=COLORS, width=0.45, ax=axes[1, 0]
)
axes[1, 0].set_title("C. Star Ratio (Concentration at Depth 1)", pad=10)
axes[1, 0].set_ylabel("Share of replies at Depth 1")
axes[1, 0].set_xlabel("Claim Authenticity")

# 6D: Cascade Size (Log Scale)
sns.boxplot(
    data=cascade_df, x="claim_type", y="size",
    palette=COLORS, width=0.45, ax=axes[1, 1]
)
axes[1, 1].set_yscale("log")
axes[1, 1].set_title("D. Total Cascade Size (Posts per Claim)", pad=10)
axes[1, 1].set_ylabel("Total Posts (Log Scale)")
axes[1, 1].set_xlabel("Claim Authenticity")

fig.suptitle("Leskovec Cascade Dynamics: Structural Topologies of COVID Fake vs. True Diffusion", y=0.99, fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(CASCADE_DIR / "6_cascade_shapes_leskovec.png")
plt.close(fig)
print("Saved: figures/cascade_structure/6_cascade_shapes_leskovec.png")

print("\n" + "=" * 80)
print("ALL 5 WORKFLOW STEPS SUCCESSFULLY COMPLETED AND FIGURES UPDATED!")
print("=" * 80)

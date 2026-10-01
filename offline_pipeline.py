import os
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
FIG_DIR.mkdir(exist_ok=True)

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
covid_df["engagement"] = covid_df["like_count"] + 3.0 * covid_df["retweet_count"]
covid_df["claim_type"] = covid_df["group"].map({0: "COVID True", 1: "COVID Fake"})

print(f"Total COVID posts loaded: {len(covid_df):,}")

# Build parent-child propagation pairs across COVID cascades
print("--> Extracting parent-child cascade pairs...")
pairs = []
for claim_num, cdf in covid_df.groupby("claim_number"):
    by_id = {int(row["tweet_id"]): row for _, row in cdf.dropna(subset=["tweet_id"]).iterrows()}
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
                "engagement": child["engagement"],
                "parent_text": p_text,
                "child_text": c_text,
            })

pairs_df = pd.DataFrame(pairs)
print(f"Total parent-child propagation pairs: {len(pairs_df):,}")

# For comprehensive offline scoring, take all deep cascades (depth >= 4) + representative sample of shallow claims
deep_claims = pairs_df[pairs_df["depth"] >= 4]["claim_number"].unique().tolist()
sampled_claims = deep_claims + list(set(pairs_df["claim_number"].unique()) - set(deep_claims))[:25]
working_pairs = pairs_df[pairs_df["claim_number"].isin(sampled_claims)].copy().reset_index(drop=True)
print(f"Working universe for offline scoring: {len(working_pairs):,} pairs across {len(sampled_claims)} claims.")

# -----------------------------------------------------------------------------
# 2. Local Models Inference (Sentence-BERT + Toxic-BERT + Emotion/VADER)
# -----------------------------------------------------------------------------
unique_texts = list(set(working_pairs["parent_text"].unique()) | set(working_pairs["child_text"].unique()))
print(f"Unique texts to score: {len(unique_texts):,}")

# B. Sentence-BERT for Semantic Drift
print("--> [1/3] Generating dense sentence embeddings (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
embeddings = embed_model.encode(unique_texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
emb_map = {t: emb for t, emb in zip(unique_texts, embeddings)}

# C. Toxic-BERT for 6 Harm Dimensions
print("--> [2/3] Scoring toxicity categories (unitary/toxic-bert)...")
toxic_model_name = "unitary/toxic-bert"
tok = AutoTokenizer.from_pretrained(toxic_model_name)
tmodel = AutoModelForSequenceClassification.from_pretrained(toxic_model_name).to(device)
tmodel.eval()

CATEGORIES = ["toxicity", "severe_toxic", "profanity", "violence", "harassment", "hate"]
tox_map = {}
batch_size = 64
for i in range(0, len(unique_texts), batch_size):
    batch = unique_texts[i : i + batch_size]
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

# D. VADER for Emotional Negativity & Hostility
print("--> [3/3] Scoring emotional sentiment (VADER)...")
sia = SentimentIntensityAnalyzer()
vader_map = {t: sia.polarity_scores(t) for t in unique_texts}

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

working_pairs["semantic_change"] = sem_changes
working_pairs["toxicity_delta"] = tox_deltas
working_pairs["child_toxicity"] = child_tox
working_pairs["child_harassment"] = child_harass
working_pairs["child_hate"] = child_hate
working_pairs["child_violence"] = child_violence
working_pairs["child_negative_emotion"] = child_neg_emotion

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
axes[0].set_title("Content Toxicity Escalation by Cascade Depth", pad=12)
axes[0].set_xlabel("Cascade Depth (Hops from Origin)")
axes[0].set_ylabel("Mean Toxic-BERT Probability")
axes[0].set_ylim(0, max(0.15, depth_stats["mean_tox"].max() * 1.3))

# 1B: Negative Emotion by Depth
sns.lineplot(
    data=depth_stats, x="depth", y="mean_neg", hue="claim_type",
    marker="s", linewidth=2.5, markersize=8, palette=palette, ax=axes[1]
)
axes[1].set_title("Emotional Negativity & Hostility by Cascade Depth", pad=12)
axes[1].set_xlabel("Cascade Depth (Hops from Origin)")
axes[1].set_ylabel("Mean Negative Emotion Score")
axes[1].set_ylim(0, max(0.2, depth_stats["mean_neg"].max() * 1.3))

for ax in axes:
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(FIG_DIR / "1_depth_vs_toxicity_emotion.png")
plt.close(fig)

# PLOT 2: Cascade Intensity by Hop Distance (Slide 12 Metric)
fig, ax = plt.subplots(figsize=(8, 5))
sns.lineplot(
    data=working_pairs, x="depth", y="intensity", hue="claim_type",
    marker="o", linewidth=2.5, markersize=8, palette=palette, ax=ax,
    errorbar=("ci", 95)
)
ax.set_title("Slide 12 Composite Cascade Intensity by Hop Distance", pad=12)
ax.set_xlabel("Cascade Depth (Hops from Origin)")
ax.set_ylabel("Intensity (0.5×Semantic Drift + 0.5×ΔToxicity)")
ax.set_ylim(0, 0.6)
ax.legend(frameon=True, facecolor="white", framealpha=0.9)
fig.tight_layout()
fig.savefig(FIG_DIR / "2_cascade_intensity_by_depth.png")
plt.close(fig)

# PLOT 3: Harm Categories at Shallow (1-2) vs Deep (4-6)
fig, ax = plt.subplots(figsize=(9, 5))
working_pairs["depth_tier"] = working_pairs["depth"].apply(
    lambda d: "Shallow (Depths 1-2)" if d in [1, 2] else ("Deep (Depths 4-6)" if d >= 4 else "Mid (Depth 3)")
)
tier_df = working_pairs[working_pairs["depth_tier"].isin(["Shallow (Depths 1-2)", "Deep (Depths 4-6)"])]
harm_summary = tier_df.groupby(["depth_tier", "claim_type"]).agg(
    Toxicity=("child_toxicity", "mean"),
    Harassment=("child_harassment", "mean"),
    Hate=("child_hate", "mean"),
    Violence=("child_violence", "mean"),
    Negativity=("child_negative_emotion", "mean"),
).reset_index().melt(id_vars=["depth_tier", "claim_type"], var_name="Harm Category", value_name="Score")

sns.barplot(
    data=harm_summary, x="Harm Category", y="Score", hue="depth_tier",
    palette=["#457b9d", "#e63946"], ax=ax
)
ax.set_title("Harm Dimensions: Shallow vs. Deep Cascade Hops", pad=12)
ax.set_ylabel("Mean Intensity Score")
ax.set_xlabel("Linguistic / Harm Dimension")
ax.legend(title="Cascade Tier", frameon=True, facecolor="white")
fig.tight_layout()
fig.savefig(FIG_DIR / "3_harm_dimensions_breakdown.png")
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
ax.set_ylabel("Total Engagement [Likes + 3×Retweets] (Symlog scale)")
fig.tight_layout()
fig.savefig(FIG_DIR / "4_intensity_vs_engagement_regression.png")
plt.close(fig)

print("--> All 4 publication-quality figures successfully created in:", FIG_DIR)

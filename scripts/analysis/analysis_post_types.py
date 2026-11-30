"""
analysis_post_types.py  --  Task A: Post-type inference
Read-only (no source files modified).
Uses: data/offline_intensity_sample.csv (already scored, has cosine_similarity)
      data/claim_propagation/claim_propagation.csv (for raw post_text at depth>=1)
"""
import re
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Load the scored sample (has cosine_similarity already)
# --------------------------------------------------------------------------
sample = pd.read_csv(ROOT / "data" / "offline_intensity_sample.csv")
print(f"Loaded offline_intensity_sample.csv: {len(sample):,} pairs")
print(f"Columns: {sample.columns.tolist()}")
print()

# --------------------------------------------------------------------------
# A. Classify each child post by text heuristics + cosine similarity
# Rules (applied in priority order):
#   1. retweet-like : cosine_similarity > 0.90  (text nearly identical to parent)
#   2. quote        : child_text contains a t.co/ URL that resolves to a tweet
#                     OR contains twitter.com/.*/status/  OR ends with a URL
#                     AND cosine_similarity <= 0.90
#   3. reply        : child_text starts with @handle (after stripping whitespace)
#                     AND cosine_similarity <= 0.90
#   4. other        : everything else
# --------------------------------------------------------------------------

STATUS_RE   = re.compile(r'https?://twitter\.com/\S+/status/\d+', re.IGNORECASE)
# t.co shortlinks — we can only check the link is present; can't resolve without API
TCO_RE      = re.compile(r'https?://t\.co/\S+', re.IGNORECASE)
REPLY_RE    = re.compile(r'^\s*@\w+')
RT_RE       = re.compile(r'^\s*RT\s+@\w+', re.IGNORECASE)

def classify_post(row):
    child  = str(row["child_text"]) if pd.notna(row["child_text"]) else ""
    sim    = row["cosine_similarity"]

    if RT_RE.match(child):
        return "retweet-like"          # explicit "RT @" prefix
    if sim > 0.90:
        return "retweet-like"          # nearly identical text even without "RT @"
    if STATUS_RE.search(child):
        return "quote"                 # contains a full status URL
    if REPLY_RE.match(child):
        return "reply"
    return "other"

sample["post_type"] = sample.apply(classify_post, axis=1)

print("=" * 60)
print("POST-TYPE DISTRIBUTION ACROSS FULL SAMPLE")
print("=" * 60)
type_counts = sample["post_type"].value_counts()
type_pct    = (type_counts / len(sample) * 100).round(1)
for t in type_counts.index:
    print(f"  {t:<20} n={type_counts[t]:>5,}  ({type_pct[t]:.1f}%)")
print()

# --------------------------------------------------------------------------
# B. By depth
# --------------------------------------------------------------------------
print("=" * 60)
print("POST-TYPE SHARE BY DEPTH")
print("=" * 60)
depth_type = (
    sample.groupby(["depth", "post_type"])
    .size()
    .unstack(fill_value=0)
)
depth_type_pct = depth_type.div(depth_type.sum(axis=1), axis=0) * 100
print("Counts:")
print(depth_type.to_string())
print()
print("Row % (share within each depth):")
print(depth_type_pct.round(1).to_string())
print()

# --------------------------------------------------------------------------
# C. Mean semantic_change and cosine_similarity by type
# --------------------------------------------------------------------------
print("=" * 60)
print("SEMANTIC CHANGE AND COSINE SIMILARITY BY POST TYPE")
print("=" * 60)
type_stats = sample.groupby("post_type").agg(
    n=("semantic_change", "count"),
    mean_sem_change=("semantic_change", "mean"),
    std_sem_change=("semantic_change", "std"),
    mean_cosine=("cosine_similarity", "mean"),
    std_cosine=("cosine_similarity", "std"),
    mean_tox=("child_toxicity", "mean"),
).round(4)
print(type_stats.to_string())
print()

# --------------------------------------------------------------------------
# D. "Meaningful change" threshold: semantic_change > 0.3 (arbitrary but common)
#    Compute separately per type
# --------------------------------------------------------------------------
THRESH = 0.30
print("=" * 60)
print(f"% of pairs with semantic_change > {THRESH} (meaningful change), by type")
print("=" * 60)
for t in sample["post_type"].unique():
    sub = sample[sample["post_type"] == t]
    pct = (sub["semantic_change"] > THRESH).mean() * 100
    print(f"  {t:<20} {pct:.1f}%  (n={len(sub):,})")
print()

# --------------------------------------------------------------------------
# E. Mean semantic_change by type AND depth
# --------------------------------------------------------------------------
print("=" * 60)
print("MEAN SEMANTIC_CHANGE BY (DEPTH x POST_TYPE)")
print("=" * 60)
cross = sample.groupby(["depth", "post_type"])["semantic_change"].agg(["mean","count"])
cross.columns = ["mean_sem_change", "n"]
print(cross.round(4).to_string())
print()

# --------------------------------------------------------------------------
# F. What does FibVID documentation say about edge collection?
#    (From README and network_model_sample.py — read-only text summary)
# --------------------------------------------------------------------------
print("=" * 60)
print("FIBVID DOCUMENTATION SUMMARY (propagation edge collection)")
print("=" * 60)
print("""
From data/README.md (lines 34-35):
  'origin_tweet.csv: assurance that correct origin tweets were collected ...
   tweet user, tweet id, retweet count, post text, hashtag, like count,
   create date, group, and similarity.'
  'claim_propagation.csv: claim propagation that includes claim number,
   parent user, parent id, tweet user, tweet id, retweet count, post text,
   hashtag, like count, create date, group, depth.'

  The README does NOT specify whether the propagation contains only retweets,
  or also replies and quote-tweets. No edge-type label is documented.

From data/network_model/network_model_sample.py (lines 30-48):
  Depth is RE-COMPUTED in the network model script using a BFS/iterative
  expansion from origin nodes (where parent_id IS NaN or 0).
  The origin detection uses: if np.isnan(temp_claim['parent_id'][i])
  -- NOTE: in the raw CSV parent_id == 0 (integer), not NaN, for origins.
  So the network_model_sample.py may mis-identify origins unless the CSV
  loaded there has NaN parent_ids (possible if it uses a different encoding).

  The parent_id field records DIRECT PARENT in the propagation chain.
  No indication of whether edges are retweet, reply, or quote.

From the FibVID paper abstract (README.md lines 5, 14-15):
  'we collect the claim-related tweets and retweets from Twitter'
  -- The abstract says 'tweets and retweets', suggesting the collection
     WAS intended to include retweets, but replies and quote-tweets may
     also be present as a byproduct of the Twitter search API.
  The collection used keyword search, NOT conversation-thread expansion,
  so depth may reflect keyword-chain co-occurrence rather than a strict
  retweet tree. This is a critical ambiguity for interpreting depth as
  'hop distance from origin'.
""")

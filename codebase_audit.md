# SocComp Codebase Audit — Full Read-Only Investigation

> **All claims cite file:line. Nothing was modified.**

---

## 0. One-Paragraph Plain-English Summary

The pipeline loads the **FibVID** `claim_propagation.csv` file, filters to the 184 COVID claims (groups 0 and 1), and reconstructs parent-child tweet pairs by matching each tweet's `parent_id` to its parent tweet within the same cascade. It then deduplicates the unique texts and scores them with three local models: **Sentence-BERT** (`all-MiniLM-L6-v2`) for semantic embeddings, **Toxic-BERT** (`unitary/toxic-bert`) for six harm-dimension probabilities, and **VADER** for rule-based negative emotion. From those scores it computes per-pair metrics — a cosine-distance semantic change score and an absolute multi-category toxicity delta — min-max normalises the toxicity delta across the working dataset, and combines both components with equal (0.5 / 0.5) weights into a composite "intensity" score. Finally it generates seven publication figures covering cascade-shape topology (Leskovec metrics), toxicity/emotion by depth, the composite intensity by depth, harm-dimension breakdowns, semantic-similarity baselines, and engagement vs. depth. The pipeline exists in two largely parallel flavours: `offline_pipeline.py` (a small 10-claim sample, depth-1-only in its cached CSV) and `run_comprehensive_analysis.py` (a stratified 6,009-pair sample across all depths), plus earlier prototypes `intensity_pilot.py` and `plot_engagement.py`.

---

## 1. Pipeline Map (Task 1)

### Scripts, Inputs, and Outputs

| # | Script | Role | Input | Output |
|---|--------|------|-------|--------|
| 0 | [`data_quality_check.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data_quality_check.py) | One-off schema audit | `claim_propagation.csv`, `news_claim.csv`, `origin_tweet.csv`, `user_information/*.csv` | Console report only |
| 1 | [`intensity_pilot.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py) | Prototype (12-claim pilot) | `claim_propagation.csv`, optional `MODER8R_API_KEY` env var | `data/pilot_intensity_sample.csv` |
| 2 | [`plot_engagement.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/plot_engagement.py) | Standalone engagement figure | `claim_propagation.csv` | `figures/engagement/5_likes_vs_retweets_by_depth.png` |
| 3 | [`offline_pipeline.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py) | Main pipeline (10-claim sample) | `claim_propagation.csv`; caches in `data/cache/` | `data/offline_intensity_results.csv`; overwrites figs 1–5 |
| 4 | [`run_comprehensive_analysis.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py) | Comprehensive pipeline (all claims) | `claim_propagation.csv`; same caches | `data/offline_intensity_sample.csv`, `data/cascade_shape_metrics.csv`; overwrites **all 7 figures** |
| 5 | `data_analysis.ipynb` | Exploratory notebook | (shares same data dir) | Not audited (binary) |
| 6 | `offline_toxicity_intensity_analysis.ipynb` | Toxicity analysis notebook | (shares same data dir) | Not audited (binary) |

> **Note**: Steps 3 and 4 both write figures 1–5. Step 4 is the latest run; figures **currently on disk** come from `run_comprehensive_analysis.py`.

### Data Flow Diagram

```
claim_propagation.csv (221,253 rows, 295 claims)
        |
        v  filter group in {0,1}
COVID subset (160,670 rows, 184 claims)
        |
        v  parent_id lookup + text length > 3 filter
Parent-Child Pairs (154,741 total available; 4,761 silently dropped)
        |
        +--[offline_pipeline.py]-- sample 10 claims (env-controlled)
        |       |
        |       v  Sentence-BERT  (cache: embeddings_all-MiniLM-L6-v2.pkl)
        |       |  Toxic-BERT     (cache: toxicity_unitary-toxic-bert.pkl)
        |       |  VADER          (cache: vader_scores.pkl)
        |       v
        |   3,912-pair scored CSV -> offline_intensity_results.csv
        |   Figures 1-5 (depth-1-only in cached output)
        |
        +--[run_comprehensive_analysis.py]-- stratified 6,009-pair sample
                |
                v  Sentence-BERT  (cache: embeddings_MiniLM.pkl)
                |  Toxic-BERT     (cache: toxicity_toxicbert.pkl)
                |  VADER          (cache: vader_scores.pkl <- shared)
                v
            6,009-pair scored CSV  ->  offline_intensity_sample.csv
            cascade_shape_metrics.csv (per-claim Leskovec stats)
            Figures 1-7 (current on-disk figures)
```

### Which Script Produced Which Figure?

All figures currently in `figures/` were **last produced by `run_comprehensive_analysis.py`**.

| Figure file | What it shows | Lines |
|---|---|---|
| `1_depth_vs_toxicity_emotion.png` | Toxic-BERT toxicity & VADER negativity by depth 1–6, by claim type | [run_comprehensive_analysis.py:462–497](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L462-L497) |
| `2_cascade_intensity_by_depth.png` | **Signed** toxicity delta (child−parent) by depth 1–6 | [run_comprehensive_analysis.py:499–516](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L499-L516) |
| `3_harm_dimensions_breakdown.png` | 5 harm dims as line plots across depths 1–6 | [run_comprehensive_analysis.py:518–549](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L518-L549) |
| `4_intensity_vs_engagement_regression.png` | Regplot: child toxicity vs likes/retweets (symlog) | [run_comprehensive_analysis.py:551–584](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L551-L584) |
| `5_likes_vs_retweets_by_depth.png` | Mean/median likes & RTs, % with ≥1, by depth | [run_comprehensive_analysis.py:119–171](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L119-L171) |
| `6_cascade_shapes_leskovec.png` | Max depth distribution, structural virality, star ratio, cascade size | [run_comprehensive_analysis.py:665–709](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L665-L709) |
| `7_similarity_mutation_baseline.png` | Boxplot: parent-child vs within-claim vs cross-claim cosine similarity | [run_comprehensive_analysis.py:403–418](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L403-L418) |

> **Mismatch warning**: `offline_pipeline.py` *also* saves `2_cascade_intensity_by_depth.png` but plots the **composite** (0.5×semantic + 0.5×toxicity_delta_norm), while `run_comprehensive_analysis.py` overrides it with the **signed toxicity delta only**. If you last ran only `offline_pipeline.py`, your slides show the composite, not the signed delta.

---

## 2. Data Details (Task 2)

### What is one row of `claim_propagation.csv`?

**One row = one tweet** collected in the context of a specific news claim.

Columns (verified by direct read; schema also documented in [`data_quality_check.py:33`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data_quality_check.py#L33)):

| Column | Type | Notes |
|--------|------|-------|
| `tweet_user` | int | Pseudonymised user ID |
| `tweet_id` | int64 | Twitter tweet ID |
| `like_count` | float/int | Likes at collection time |
| `depth` | int | Hops from origin (0 = origin) |
| `parent_user` | int | Pseudonymised parent user |
| `create_date` | ISO string | UTC timestamp |
| `parent_id` | int | Tweet ID of immediate parent; **0 at depth 0** |
| `retweet_count` | float/int | Retweets at collection time |
| `post_text` | str | Full tweet text |
| `claim_number` | int | Links to `news_claim.csv` via `claim_num` |
| `group` | int | 0=COVID True, 1=COVID Fake, 2=Non-COVID True, 3=Non-COVID Fake |
| `hashtag` | str | Hashtags extracted (often NaN) |

**There is no `comment_count`, `reply_count`, `tweet_type`, or `type` column.**

### How is depth computed and how are parent-child links established?

`depth` is a **pre-computed field supplied by the FibVID dataset** ([`data/README.md:35`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data/README.md#L35)). The code does not recompute it.

Parent-child links: each child's `parent_id` is looked up in a `by_id` dict built from the same claim's tweets ([`offline_pipeline.py:108–119`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L108-L119), [`run_comprehensive_analysis.py:179–202`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L179-L202)). `parent_id == 0` is skipped.

Empirically: 1,168 rows have `parent_id == 0` — all at `depth == 0`. No depth/parent_id mismatches found.

### What post types exist at depth ≥ 1?

**No `tweet_type` or `type` column** — the code cannot and does not distinguish retweets, quote-tweets, and replies. There is no type-filter anywhere in [`offline_pipeline.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py) or [`run_comprehensive_analysis.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py).

- Posts starting with `"RT @"` (classic retweet marker): **28 out of 159,502** depth-≥1 posts (0.02%). Nearly zero — suggesting the dataset is dominated by replies/quote-tweets, or FibVID stripped the `RT @` prefix.
- **2,762 posts have null `post_text`**; silently dropped during pair building — no warning printed ([`offline_pipeline.py:124`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L124), [`run_comprehensive_analysis.py:190`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L190)).
- A pure retweet's text would be ≈ identical to its parent → semantic_change ≈ 0, which is correct behaviour. The pilot script acknowledges this at [`intensity_pilot.py:244`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py#L244).
- **Total dropped pairs**: 4,761 out of 159,502 (3.0%).
- Count by type: **cannot be determined from this dataset** — the `type` information is absent.

### How are the 184 COVID claims filtered?

Filter: `df_prop[df_prop["group"].isin([0, 1])]` ([`offline_pipeline.py:78`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L78), [`run_comprehensive_analysis.py:62`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L62))

Full dataset: 295 unique `claim_number` values in `claim_propagation.csv`; 1,353 rows in `news_claim.csv`. After filtering: **184 unique COVID claim numbers** — confirmed by recomputation.

---

## 3. Metric Audit (Task 3)

### a) `semantic_change`

| Aspect | Detail | Citation |
|--------|--------|---------|
| Model | `sentence-transformers/all-MiniLM-L6-v2` | [`offline_pipeline.py:225`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L225), [`run_comprehensive_analysis.py:249`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L249) |
| Embedding dim | 384 (standard for this model) | HuggingFace model card |
| Normalization at encode | `normalize_embeddings=True` → L2-normalised unit vectors | [`offline_pipeline.py:230`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L230) |
| Cosine formula | `np.dot(p_emb, c_emb)` — correct because vectors are already L2-normalised | [`offline_pipeline.py:307`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L307) |
| Final formula | `max(0.0, min(1.0, 1.0 - cos_sim))` clipped to [0,1] | [`offline_pipeline.py:308`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L308) |
| **Text preprocessing?** | **NO.** Raw `post_text` with URLs, @mentions, hashtags is passed directly. | [`offline_pipeline.py:121–122`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L121-L122) |
| Prototype (not current) | `intensity_pilot.py` has `normalize_text()` but uses Jaccard+SequenceMatcher, not SBERT. | [`intensity_pilot.py:16–23`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py#L16-L23) |

**Could replies inflate it?** Yes. Since post type is undistinguished, a reply on an orthogonal subtopic scores the same as a semantically drifted repost. The within-claim baseline partially controls for this but uses the same uncleaned texts.

**Observed values** (`offline_intensity_sample.csv`): mean = **0.724**, std = **0.160**.

### b) `toxicity_delta`

Two different formulas exist across scripts — **critical discrepancy**:

| Script | Formula | Type | Citation |
|--------|---------|------|---------|
| `offline_pipeline.py` | `sum(abs(c_tox[c] - p_tox[c]) for c in CATEGORIES)` | **Absolute** sum over 6 categories | [`offline_pipeline.py:314`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L314) |
| `run_comprehensive_analysis.py` | `signed_toxicity_delta = ctox["toxicity"] - ptox["toxicity"]` AND `abs_toxicity_delta = sum(abs(...))` | Both exist | [`run_comprehensive_analysis.py:316–317`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L316-L317) |

**Categories**: `["toxicity", "severe_toxic", "profanity", "violence", "harassment", "hate"]` ([`offline_pipeline.py:241`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L241)).

**Does a less-toxic child increase the score?** **YES** — `abs()` means de-escalation inflates the metric identically to escalation in `offline_pipeline.py`'s composite and in `abs_toxicity_delta`. The figure `2_cascade_intensity_by_depth.png` currently on disk uses the **signed** delta (from `run_comprehensive_analysis.py`) which does distinguish direction — but only for the `toxicity` category alone, not all 6.

### c) Normalization

| Aspect | Detail | Citation |
|--------|--------|---------|
| Scope | **Global** across entire working dataset (not per-claim, not per-depth) | [`offline_pipeline.py:344`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L344) |
| Formula | `(x - min) / (max - min)` | Same line |
| Outlier effect | **Yes** — a single high-delta outlier compresses all other values. Theoretical max = 6.0 (6 categories each in [0,1]); actual max = 4.43 |
| `offline_pipeline.py` lo/hi | lo = 0.000015, hi = 4.044608 | recomputed from `offline_intensity_results.csv` |
| `run_comprehensive_analysis.py` lo/hi | lo = 0.000011, hi = 4.431366 | recomputed from `offline_intensity_sample.csv` |

Distribution: `abs_delta_norm` mean = 0.081, std = 0.163 — **highly right-skewed**.

### d) The Composite

| Script | Formula | Weights |
|--------|---------|---------|
| [`offline_pipeline.py:348`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L348) | `0.5 × semantic_change + 0.5 × toxicity_delta_norm` | 0.5 / 0.5 |
| [`run_comprehensive_analysis.py:347`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L347) | `0.5 × semantic_change + 0.5 × abs_delta_norm` (called `old_composite_intensity`) | 0.5 / 0.5 |
| [`intensity_pilot.py:177`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py#L177) | `0.45 × harm_delta + 0.35 × semantic_change + 0.20 × engagement_score` | Different (prototype only) |

**Component statistics** (recomputed from `offline_intensity_sample.csv`):

| Component | Mean | Std |
|-----------|------|-----|
| `semantic_change` | 0.724 | 0.160 |
| `abs_delta_norm` | 0.081 | 0.163 |
| `old_composite_intensity` | 0.402 | 0.117 |

**Which dominates variance?** Both components have similar std (~0.16), so they contribute roughly equally to the composite's variance. But `semantic_change` dominates the **mean level** — it pushes the composite to ~0.40 regardless of toxicity, while toxicity creates occasional high-outlier spikes.

### e) VADER and Toxic-BERT specifics

| Tool | Checkpoint | Citation |
|------|-----------|---------|
| Sentence-BERT | `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace) | [`offline_pipeline.py:225`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L225) |
| Toxic-BERT | `unitary/toxic-bert` — multi-label, 6 sigmoid outputs | [`offline_pipeline.py:249–251`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L249-L251) |
| VADER | NLTK `SentimentIntensityAnalyzer` — rule-based, no external checkpoint | [`offline_pipeline.py:280`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L280) |

`harassment` is index 4 of Toxic-BERT's 6 sigmoid outputs ([`offline_pipeline.py:265`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L265)).

**Moder8r**: defined and called in the **prototype only** ([`intensity_pilot.py:57–124`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py#L57-L124)). **Not used** in `offline_pipeline.py` or `run_comprehensive_analysis.py`.

**Perspective API**: not referenced anywhere in the codebase.

### f) Memoization / deduplication

Texts are deduplicated before scoring ([`offline_pipeline.py:210–214`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L210-L214)). The pair list is built first; unique texts are scored; scores are re-attached per-pair from a dict lookup ([`offline_pipeline.py:304–321`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L304-L321)). This is **correct** — deduplication does not collapse pairs, only avoids re-scoring identical text strings. Deduping does not change which parent-child pairs are counted.

---

## 4. Task 4 Results — Recomputed Against Actual Data

### 4.1 Mean Composite Intensity by Depth

Source: `offline_intensity_sample.csv` (from `run_comprehensive_analysis.py`).
Composite = `old_composite_intensity = 0.5×semantic_change + 0.5×abs_delta_norm`.

| Depth | Claim Type | n (pairs) | Mean | 95% CI |
|-------|-----------|-----------|------|--------|
| 1 | COVID Fake | 1,031 | 0.3909 | [0.383, 0.398] |
| 1 | COVID True | 369 | 0.4053 | [0.393, 0.418] |
| 2 | COVID Fake | 1,043 | 0.4006 | [0.394, 0.408] |
| 2 | COVID True | 157 | 0.4144 | [0.394, 0.434] |
| 3 | COVID Fake | 1,105 | 0.4072 | [0.401, 0.414] |
| 3 | COVID True | 95 | 0.4077 | [0.384, 0.431] |
| 4 | COVID Fake | 886 | 0.4034 | [0.396, 0.411] |
| 4 | COVID True | 114 | 0.4078 | [0.385, 0.431] |
| 5 | COVID Fake | 653 | 0.4186 | [0.410, 0.427] |
| 5 | COVID True | 147 | 0.4030 | [0.383, 0.423] |
| 6 | COVID Fake | 409 | 0.3855 | [0.375, 0.397] |
| 6 | COVID True | 0 | — | — |

> **Verdict: NOT SUPPORTED.** Differences across depths 1–6 are ≈ 0.01–0.03 units — within overlapping 95% CIs. Depth 6 drops relative to depth 5. There is no monotonic increase.

### 4.2 Harm Dimensions: Shallow (1–2) vs Deep (4–6) — Statistical Tests

Source: `offline_intensity_sample.csv`. Welch t-tests pooled across claim types.

| Metric | Shallow (D1–2) mean ± SD | Deep (D4–6) mean ± SD | t | p | Sig? |
|--------|--------------------------|-----------------------|---|---|------|
| Toxicity | 0.148 ± 0.296 | 0.165 ± 0.304 | −1.94 | 0.053 | No |
| Harassment | 0.064 ± 0.193 | 0.064 ± 0.185 | 0.14 | 0.889 | No |
| Hate | 0.0079 ± 0.048 | 0.0074 ± 0.040 | 0.38 | 0.704 | No |
| Violence | 0.0037 ± 0.031 | 0.0033 ± 0.031 | 0.49 | 0.624 | No |
| Profanity | 0.063 ± 0.204 | 0.071 ± 0.214 | −1.24 | 0.215 | No |
| Negativity (VADER) | 0.111 ± 0.153 | 0.114 ± 0.156 | −0.57 | 0.572 | No |

> **Verdict: NOT SUPPORTED.** Zero out of six metrics reach p < 0.05. All shallow-vs-deep differences are within error bars.

### 4.3 Claims and Posts at Each Depth

| Depth | Posts (non-origin) | Claims contributing |
|-------|---------------------|---------------------|
| 1 | 66,220 | 150 |
| 2 | 48,624 | 113 |
| 3 | 30,614 | 83 |
| 4 | 9,851 | 36 |
| 5 | 3,779 | 18 |
| **6** | **414** | **3** |

Depth 6 is driven by **3 claims only**. Any point estimate at depth 6 is anecdotal.

### 4.4 Within-Claim Composition Control (Claims Reaching Depth ≥ 4)

Restricting to 26 claims that reach depth ≥ 4 (3,668 pairs from `offline_intensity_sample.csv`):

| Metric | Shallow (D1–2) mean | Deep (D4–6) mean | t | p | Sig? |
|--------|---------------------|------------------|---|---|------|
| Toxicity | 0.139 | 0.165 | −2.29 | 0.022 | Yes * |
| Composite | 0.393 | 0.405 | −2.74 | 0.006 | Yes ** |

> **Verdict: PARTLY SUPPORTED.** A small but statistically significant effect (~0.012 composite units) survives within deep-reaching claims. However, standard errors are understated because tests are post-level, not claim-level. The absolute magnitude is small.

### 4.5 Engagement by Depth

Source: raw `claim_propagation.csv` (all COVID posts, not sampled pairs).

| Depth | n posts | n claims | % zero likes | % zero RTs | Mean likes | Median likes | Mean RTs | Median RTs |
|-------|---------|---------|--------------|------------|------------|-------------|---------|-----------|
| 1 | 66,220 | 150 | 40.9% | 62.0% | 264.83 | 1 | 64.52 | 0 |
| 2 | 48,624 | 113 | 55.3% | 73.6% | 166.85 | 0 | 40.00 | 0 |
| 3 | 30,614 | 83 | 54.9% | 74.4% | 154.54 | 0 | 38.54 | 0 |
| 4 | 9,851 | 36 | 54.1% | 75.0% | 173.83 | 0 | 51.97 | 0 |
| 5 | 3,779 | 18 | 59.4% | 76.3% | 86.74 | 0 | 20.19 | 0 |
| **6** | **414** | **3** | **22.9%** | **44.4%** | **544.21** | **3** | **113.60** | **1** |

> **Verdict on depth-6 spike: NOT representative.** The mean of 544 likes at depth 6 is driven by a few viral posts within 3 claims. Median = 3. Medians are 0 at depths 2–5. Engagement is massively zero-inflated and right-skewed throughout.

---

## 5. Prioritized Problems (Task 5)

### P1 — CRITICAL: No post-type distinction
[`offline_pipeline.py` pairs loop](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L106-L140); [`run_comprehensive_analysis.py:178–202`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L178-L202)

Retweets, replies, and quote-tweets are all treated identically. The dataset has no `tweet_type` column, and the code makes no attempt to infer type. Since only 28 of 159k posts start with "RT @", it is unclear what most posts are. This limits interpretability of `semantic_change` as a "linguistic mutation" measure.

### P2 — CRITICAL: Absolute vs signed delta conflation across scripts
[`offline_pipeline.py:314`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L314) vs [`run_comprehensive_analysis.py:316–317`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L316-L317)

`offline_pipeline.py` uses `abs()` — de-escalation inflates the metric equally to escalation. `run_comprehensive_analysis.py`'s figure uses the signed delta — but only for the `toxicity` category alone. These two scripts measure different things and overwrite the same figure filename.

### P3 — HIGH: Global min-max normalization is dataset-relative
[`offline_pipeline.py:344–345`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L344-L345), [`run_comprehensive_analysis.py:345–346`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L345-L346)

The min and max are computed over the current working dataset. A single outlier (actual max = 4.43) compresses the bulk of values near 0. The normalized delta is not comparable across script runs or subsamples.

### P4 — HIGH: Hard-coded absolute file path
[`offline_pipeline.py:18`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L18)

`ROOT = Path(r"c:\Users\khann\CSAI1\ProjectsJMD\SocComp")` fails on any other machine. `run_comprehensive_analysis.py:23` correctly uses `Path(__file__).resolve().parent`.

### P5 — HIGH: Depth-6 not annotated in figures
[`run_comprehensive_analysis.py:499–516`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L499-L516) (and others)

The depth-6 data point represents 3 claims and is plotted without any annotation, n-label, or warning. Any visible "trend" reaching depth 6 is anecdotal.

### P6 — HIGH: Origin selection is fragile
[`offline_pipeline.py:109–111`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L109-L111)

`cdf.sort_values(["depth", "create_date"]).iloc[0]` selects the origin by sort order. If two posts share depth=0 and identical/NaT timestamps, the origin is chosen arbitrarily. The code does not assert that depth-0 is unique per claim.

### P7 — MEDIUM: Silent NaN/drop handling — no counters
[`offline_pipeline.py:115`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L115), [`offline_pipeline.py:124`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L124)

4,761 pairs (3.0%) are dropped silently due to null text or missing parent. No warning or counter is printed.

### P8 — MEDIUM: Error bars assume independence; posts are nested within claims
[`run_comprehensive_analysis.py:471–473`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L471-L473) (`errorbar=("ci", 95)`)

`sns.lineplot` bootstrap CIs treat observations as i.i.d. The OLS regressions correctly cluster by claim, but the visual CIs in figures 1, 2, 3 do not. Displayed error bands are too narrow.

### P9 — MEDIUM: Two separate Sentence-BERT caches
[`offline_pipeline.py:218`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L218) (`embeddings_all-MiniLM-L6-v2.pkl`) vs [`run_comprehensive_analysis.py:241`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L241) (`embeddings_MiniLM.pkl`)

Both load the same model but write to different cache files. The VADER cache is shared (`vader_scores.pkl`) but embedding caches are separate — no cache reuse between the two scripts.

### P10 — MEDIUM: `offline_intensity_results.csv` only contains depth-1 pairs
[`offline_pipeline.py:151–166`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L151-L166)

The 10-claim sample selected by `offline_pipeline.py` (with defaults: 5 deep + 5 shallow claims) happens to produce only depth-1 pairs in the cached CSV (`{1: 3912}`). The composite metric is not validated across multiple depths from this script.

### P11 — LOW: Magic numbers not documented
- [`run_comprehensive_analysis.py:208`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L208): `{1: 1400, 2: 1200, 3: 1200, 4: 1000, 5: 800, 6: 409}` — no rationale given.
- [`intensity_pilot.py:176`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/intensity_pilot.py#L176): `min(1.0, engagement / 5000.0)` — arbitrary cap.

### P12 — LOW: Cross-claim baseline uses fixed offset
[`run_comprehensive_analysis.py:387–390`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/run_comprehensive_analysis.py#L387-L390)

Cross-claim pairs are formed as `(i, i+500) % len(sample_pairs)`. This is an ad-hoc sliding window, not a random sample, and may accidentally pair posts from the same claim near array boundaries.

---

## 6. Proposed Regression Setup (not implemented)

**RQ**: Does composite intensity at the post level predict engagement?

### Outcome
- Primary: `retweet_count` (count, zero-inflated, heavy tail)
- Secondary: `like_count`

### Recommended Model
**Hurdle Negative Binomial** (or Zero-Inflated NB):
- **Zero hurdle**: logistic model for P(any engagement > 0)
- **Count part**: negative binomial for count given > 0

Simpler alternative already in code: `log1p(retweet_count)` OLS — acceptable but discards the structural zero information.

### Predictors

| Variable | Role | Notes |
|----------|------|-------|
| `semantic_change` | Primary predictor | Continuous [0,1]; use raw, not composite |
| `abs_toxicity_delta` | Primary predictor | Use raw (not normalised) |
| `signed_toxicity_delta` | Exploratory | Direction of escalation |
| `child_toxicity` | Level control | Absolute toxicity of child post |
| `child_negative_emotion` | Level control | VADER neg score |

### Controls

| Variable | Notes |
|----------|-------|
| `C(depth)` | Depth fixed effects (or polynomial) |
| `is_fake` | Claim authenticity (group == 1) |
| Claim-level FEs | Recommended: absorbs all unobserved claim-level heterogeneity |
| `log(days_since_origin)` | Time-decay control; derive from `create_date` in raw data |

### Handling Clustering
- **Option A** (already in code): cluster-robust SEs with `cov_type="cluster"` on `claim_number`
- **Option B** (recommended): claim-level fixed effects in the formula — controls for all unobserved claim-level confounders at the cost of not estimating claim-level predictors
- **Option C**: mixed-effects (`claim_number` as random intercept) via `statsmodels MixedLM` or R `lme4`

### Handling Excess Zeros and Heavy Tails
- Use hurdle/ZINB model, or analyse only posts with ≥1 RT separately and report both
- Always report **median** alongside mean; log-transform or rank-transform outcomes for OLS
- Flag: median engagement is **0** at depths 2–5; any mean-based claim about "engagement increasing with depth" would be driven entirely by outliers

### Key Threat to Validity
**Survival/selection bias**: posts that reach depth ≥ 4 are children of posts that were retweeted enough to reach that depth — they belong to inherently more-viral claims. Claim-level fixed effects address this. The significant within-claim result (Task 4.4) is encouraging but uses post-level SEs, not claim-level.

# Follow-Up Analysis: Tasks A–D

> Read-only. Three new scripts written: [`analysis_post_types.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_post_types.py), [`analysis_claim_level.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_claim_level.py), [`analysis_mixed_effects.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_mixed_effects.py). All numbers below are freshly computed.

---

## A. Post-Type Inference

### Classification Rules (applied in priority order)

1. **retweet-like**: `cosine_similarity > 0.90` OR starts with `"RT @"`
2. **quote**: contains `twitter.com/.*/status/\d+` URL (and cosine ≤ 0.90)
3. **reply**: starts with `@handle` (and cosine ≤ 0.90, not a quote)
4. **other**: everything else

Source: [`analysis_post_types.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_post_types.py), applied to `offline_intensity_sample.csv` (6,009 pairs).

### Overall Distribution

| Post Type | n | Share |
|-----------|---|-------|
| other | 5,522 | 91.9% |
| reply | 483 | 8.0% |
| retweet-like | 4 | 0.07% |
| **quote** | **0** | **0%** |

> [!IMPORTANT]
> **Zero posts match the full `twitter.com/.*/status/` URL pattern** — meaning either quote-tweets are not present, or their embedded status links use `t.co` shortlinks that cannot be resolved without the API. The "quote" category cannot be identified from text alone.
> The near-absence of retweet-like pairs (4 out of 6,009 = 0.07%) confirms the dataset is **almost entirely replies and unclassified posts**, not native retweets.

### Share by Depth

| Depth | other (%) | reply (%) | retweet-like (%) |
|-------|-----------|-----------|------------------|
| 1 | 93.4% | 6.6% | 0.0% |
| 2 | 92.2% | 7.8% | 0.0% |
| 3 | 91.6% | 8.3% | 0.1% |
| 4 | 92.0% | 7.8% | 0.2% |
| 5 | 89.4% | 10.5% | 0.1% |
| 6 | 91.4% | 8.6% | 0.0% |

Reply share is **stable across depths** (~7–10%), with a marginal uptick at depth 5. No systematic compositional shift by depth.

### Mean Semantic Change by Type

| Post Type | n | Mean semantic_change | Std | Mean cosine_sim | Mean child_toxicity |
|-----------|---|---------------------|-----|-----------------|---------------------|
| other | 5,522 | 0.7226 | 0.161 | 0.277 | 0.156 |
| reply | 483 | 0.7436 | 0.148 | 0.256 | 0.132 |
| retweet-like | 4 | 0.2013 | 0.297 | 0.799 | 0.473 |

> **Replies have slightly *higher* semantic_change than "other" posts (0.744 vs 0.723)** — replies are not pulling the mean down. Both categories are nearly identical in semantic drift. The 4 retweet-like pairs correctly score near 0.20 (low drift). This partially validates the metric: the few near-duplicate texts score low.

### % of Pairs with "Meaningful Change" (semantic_change > 0.30)

| Post Type | % with change > 0.30 |
|-----------|----------------------|
| other | 99.0% |
| reply | 99.6% |
| retweet-like | 25.0% |

> [!WARNING]
> **99%+ of all "other" and "reply" posts show semantic_change > 0.30.** This means `semantic_change` has essentially no discriminating power between pairs in this dataset — nearly every parent-child pair scores as "meaningfully different." The metric saturates at the high end. The semantic drift signal is almost entirely driven by the absolute level of cosine dissimilarity between any two COVID tweets (~0.72 on average), not by escalation at deeper hops.

### What FibVID Documentation Says About Propagation Edge Collection

From [`data/README.md:34–35`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data/README.md#L34-L35):
> *"claim_propagation.csv: claim propagation that includes claim number, parent user, parent id, tweet user, tweet id, retweet count, post text, hashtag, like count, create date, group, depth."*

The README **does not specify edge types** (retweet / reply / quote). No `tweet_type` column is documented anywhere.

From the abstract ([`data/README.md:5`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data/README.md#L5), [`data/README.md:14–15`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data/README.md#L14-L15)):
> *"we collect the claim-related tweets and retweets from Twitter"*
> *"the generated search query was deployed through our Twitter crawler"*

**Critical ambiguity**: FibVID collected posts via **keyword search**, not by following retweet trees. This means `depth` and `parent_id` may reflect **keyword co-occurrence chains** (tweet A mentions claim keyword → tweet B replies to A → depth 2) rather than a strict broadcast cascade. A reply that disagrees with a claim would be included at depth=1 with `parent_id` = the disagreed-with tweet.

From [`data/network_model/network_model_sample.py:30–48`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/data/network_model/network_model_sample.py#L30-L48):

The FibVID network model script **recomputes depth** using BFS from origin nodes detected by `np.isnan(parent_id)`. But in the actual CSV, origins have `parent_id == 0` (integer), not NaN. This means **the official FibVID network model script would incorrectly classify all rows as non-origin** unless the CSV version used there has a different encoding. This is a bug in the provided sample code, separate from your pipeline.

---

## B. Claim-Level Paired Test (Wilcoxon Signed-Rank)

**26 claims reaching depth ≥ 4**. One observation per claim = claim's mean at depths 1–2 vs claim's mean at depths 4–6. Wilcoxon signed-rank test, one-sided (H₁: deep > shallow). Bootstrap CIs (10,000 resamples) on the median of the 26 differences.

Source: [`analysis_claim_level.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_claim_level.py).

| Metric | Median shallow | Median deep | Median diff | Boot 95% CI | Wilcoxon W | p (one-sided) | Sig? |
|--------|---------------|-------------|-------------|-------------|------------|---------------|------|
| Composite (0.5×sem + 0.5×abs_delta_norm) | 0.3939 | 0.4015 | **+0.0078** | [−0.0091, +0.0259] | 223.0 | 0.119 | **No** |
| Semantic Change | 0.7131 | 0.7295 | **+0.0062** | [−0.0108, +0.0334] | 224.0 | 0.114 | **No** |
| Signed Toxicity Delta | 0.0835 | 0.0731 | **−0.0182** | [−0.0802, +0.0721] | 143.0 | 0.796 | **No** |

> [!CAUTION]
> **Zero of three metrics reach p < 0.05 at the claim level.** When you use the correct unit of analysis (one data point per claim, not one per pair), the shallow-vs-deep effect disappears entirely.
>
> The previously significant t-test results (Task 4.4 in the first audit, p = 0.006 for composite) were an artefact of pseudo-replication: treating ~3,668 post-level pairs from 26 claims as 3,668 independent observations inflated power by a factor of ~141 (3,668 / 26).
>
> Notably, **signed toxicity delta actually goes the wrong direction** (deep median 0.073 < shallow median 0.084), with p = 0.80 — there is no evidence that toxicity *increases* with depth at the claim level.

---

## C. Mixed-Effects Model

**Model**: `composite ~ depth + is_fake`, random intercept by `claim_number`

Source: [`analysis_mixed_effects.py`](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/analysis_mixed_effects.py).

### ⚠️ Model Convergence Failure

The `statsmodels MixedLM` fit **failed to converge** for both model variants:

```
SingularMatrixWarning: Random effects covariance is singular
ConvergenceWarning: The MLE may be on the boundary of the parameter space.
ConvergenceWarning: The Hessian matrix at the estimated parameter values is not positive definite.
Random intercept var (claim): 0.000000
```

**Interpretation**: The random intercept variance was driven to exactly zero. This means `statsmodels` cannot find any between-claim variance in composite intensity beyond what is explained by `depth` and `is_fake`. The Intercept and `is_fake` SEs are `NaN`. The depth coefficient (0.0055, z = 4.0) comes from the degenerate fit where the model collapses to OLS — **do not trust these standard errors**.

The singular convergence arises because the composite metric has very low between-claim variance relative to within-claim variance, making the random intercept identically zero at the MLE boundary.

### Clustered OLS (valid fallback)

These results are trustworthy because cluster-robust SEs properly account for within-claim correlation:

| Model | depth coef | Cluster SE | p | 95% CI | N pairs | N claims |
|-------|-----------|-----------|---|--------|---------|---------|
| All depths 1–6 | +0.001833 | 0.002523 | **0.467** | [−0.0031, +0.0068] | 6,009 | 130 |
| Depths 1–5 only | +0.004495 | 0.002189 | **0.040** | [+0.0002, +0.0088] | 5,600 | 130 |

**Interpretation**:
- With all depths: depth coefficient is **not significant** (p = 0.47). Depth does not predict composite intensity.
- With depth-6 removed: the coefficient becomes marginally significant (p = 0.04), but its magnitude is **0.0045 per hop** — meaning going from depth 1 to depth 5 predicts a composite increase of only **0.018 units** (on a 0–1 scale), with overlapping CIs that just barely exclude zero. This is the entire effect size claimed by the analysis.
- The depth-6 removal *increases* the coefficient, confirming that **depth-6 suppresses the apparent trend** — the 3 depth-6 claims pull the line downward.

> [!NOTE]
> The mixed-effects failure is itself informative: **there is essentially no between-claim random intercept** for composite intensity. All 130 claims start at roughly the same baseline intensity. The depth effect, if real, is tiny and not robust to depth-6 inclusion.

---

## D. Which Script/CSV Produced the Composite-by-Depth Slide Figure?

**Short answer**: The composite figure (y-axis = "Intensity (0.5×Semantic Drift + 0.5×ΔToxicity)") was produced by **`offline_pipeline.py`**, but from an **earlier version with a full-dataset run**, not from the CSV currently on disk.

### Forensic trail from git history

| Commit | Date | Event |
|--------|------|-------|
| `ec60fae` | Oct 2, 02:41 | Added `offline_pipeline.py` (293 lines) + first `offline_intensity_results.csv` + figures 1–4 |
| `b6b6dd8` | Oct 2, 02:39 | Reduced `offline_intensity_results.csv` from full to small sample; reworked offline_pipeline |
| `046f689` | Oct 13 | Added `run_comprehensive_analysis.py`; overrode figures 1–7 with new definitions |

The **y-axis label** `"Intensity (0.5×Semantic Drift + 0.5×ΔToxicity)"` appears **only in `offline_pipeline.py:409`** ([confirmed by grep](file:///c:/Users/khann/CSAI1/ProjectsJMD/SocComp/offline_pipeline.py#L409)). It does not appear in `run_comprehensive_analysis.py` or any notebook Python output.

The original `ec60fae` commit's `offline_intensity_results.csv` had **multiple depth levels** (the file was ~220k lines vs the current 3,912-row file). That earlier full-run CSV — now overwritten — was what `offline_pipeline.py` used to produce the composite-by-depth figure showing values ≈ 0.4.

**The figure currently on disk (`2_cascade_intensity_by_depth.png`) is from commit `046f689` and shows the signed toxicity delta**, not the composite. The composite-by-depth figure on your slides was generated from `offline_pipeline.py` during a **full run** (`OFFLINE_FULL_RUN=1` or before sampling was added), using data that no longer exists in the current CSV files.

### What this means for your slides

| Your slide figure | Source script | Metric shown | Data still exists? |
|---|---|---|---|
| Composite-by-depth (y-label: "0.5×Semantic Drift + 0.5×ΔToxicity") | `offline_pipeline.py` (full run) | `0.5×semantic_change + 0.5×toxicity_delta_norm` | ❌ CSV overwritten at commit `b6b6dd8` |
| Current `2_cascade_intensity_by_depth.png` on disk | `run_comprehensive_analysis.py` | `signed_toxicity_delta` (child − parent toxicity, depth 1–6) | ✅ `offline_intensity_sample.csv` |

To **reproduce the slide figure exactly**, you would need to re-run `offline_pipeline.py` with `OFFLINE_FULL_RUN=1` (env var), which would re-embed all texts using the existing caches and regenerate the composite figure across all 154,741 pairs. Given that all model caches exist, this would not require re-running SBERT or Toxic-BERT.

---

## Combined Verdict Table

| Claim | Status | Key finding |
|-------|--------|-------------|
| Monotonic composite intensity increase D1→D5 | ❌ Not supported | Range is 0.39–0.42, CIs overlap everywhere |
| Shallow vs deep harm dims differ (post-level) | ❌ Not supported | All 6 metrics p > 0.05 (Welch t-test) |
| Shallow vs deep differs within same claims | ❌ Not supported | Wilcoxon p = 0.12–0.80 at claim level |
| Signed toxicity delta increases with depth | ❌ Reversed | Claim-level median diff = −0.018 (wrong direction) |
| Mixed-effects depth slope significant | ❓ Unreliable | Model degenerate; cluster OLS: p = 0.47 (all), p = 0.04 (D1-5 only) |
| Depth-6 engagement spike is meaningful | ❌ Not supported | Driven by 3 claims; median = 3 likes |
| Dataset is mostly retweets | ❌ Not supported | 0.07% retweet-like; ~8% replies; 92% unclassified |
| Semantic_change captures linguistic mutation | ⚠️ Questionable | 99% of all pairs score > 0.30 — metric saturates |

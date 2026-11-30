"""
analysis_claim_level.py  --  Task B: Claim-level paired tests (Wilcoxon)
Read-only (no source files modified).
Uses: data/offline_intensity_sample.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RNG = np.random.default_rng(42)

def bootstrap_ci(diffs, n_boot=10000, alpha=0.05):
    """Bootstrap 95% CI for the median of diffs."""
    medians = np.array([
        np.median(RNG.choice(diffs, size=len(diffs), replace=True))
        for _ in range(n_boot)
    ])
    lo = np.percentile(medians, 100 * alpha / 2)
    hi = np.percentile(medians, 100 * (1 - alpha / 2))
    return lo, hi

sample = pd.read_csv(ROOT / "data" / "offline_intensity_sample.csv")

# Identify claims reaching depth >= 4
max_depth_per_claim = sample.groupby("claim_number")["depth"].max()
deep_claim_ids = max_depth_per_claim[max_depth_per_claim >= 4].index.tolist()
sub = sample[sample["claim_number"].isin(deep_claim_ids)].copy()

print(f"Claims reaching depth >= 4: {len(deep_claim_ids)}")
print(f"Pairs in those claims:      {len(sub):,}")
print()

metrics = {
    "old_composite_intensity": "Composite (0.5×sem + 0.5×abs_delta_norm)",
    "semantic_change":         "Semantic Change",
    "signed_toxicity_delta":   "Signed Toxicity Delta",
}

print("=" * 72)
print("PAIRED WILCOXON SIGNED-RANK TEST: CLAIM-LEVEL MEANS (SHALLOW vs DEEP)")
print("  shallow = mean at depths 1-2;  deep = mean at depths 4-6")
print("=" * 72)

results_rows = []
for col, label in metrics.items():
    shallow_means = []
    deep_means    = []
    claim_ids_used = []

    for cid in deep_claim_ids:
        cdf = sub[sub["claim_number"] == cid]
        sh  = cdf[cdf["depth"].isin([1, 2])][col]
        dp  = cdf[cdf["depth"].isin([4, 5, 6])][col]
        if len(sh) == 0 or len(dp) == 0:
            continue                      # skip if a tier has no pairs
        shallow_means.append(sh.mean())
        deep_means.append(dp.mean())
        claim_ids_used.append(cid)

    shallow_arr = np.array(shallow_means)
    deep_arr    = np.array(deep_means)
    diffs       = deep_arr - shallow_arr   # positive = deep > shallow

    stat, p_val = stats.wilcoxon(diffs, alternative="greater")  # H1: deep > shallow
    median_diff = np.median(diffs)
    ci_lo, ci_hi = bootstrap_ci(diffs)
    n_claims_used = len(diffs)

    print(f"\nMetric: {label}")
    print(f"  N claims with both tiers: {n_claims_used}")
    print(f"  Median shallow:   {np.median(shallow_arr):.5f}")
    print(f"  Median deep:      {np.median(deep_arr):.5f}")
    print(f"  Median diff (deep - shallow): {median_diff:+.5f}")
    print(f"  Bootstrap 95% CI of median diff: [{ci_lo:+.5f}, {ci_hi:+.5f}]")
    print(f"  Wilcoxon W = {stat:.1f},  one-sided p (deep > shallow) = {p_val:.4f}")

    results_rows.append({
        "metric": label,
        "n_claims": n_claims_used,
        "median_shallow": np.median(shallow_arr),
        "median_deep": np.median(deep_arr),
        "median_diff": median_diff,
        "CI_lo": ci_lo,
        "CI_hi": ci_hi,
        "wilcoxon_W": stat,
        "p_one_sided": p_val,
    })

print()
print("=" * 72)
print("SUMMARY TABLE")
print("=" * 72)
res_df = pd.DataFrame(results_rows)
for _, r in res_df.iterrows():
    sig = "**" if r["p_one_sided"] < 0.01 else ("*" if r["p_one_sided"] < 0.05 else "ns")
    print(f"  {r['metric'][:40]:<40}  diff={r['median_diff']:+.4f}  "
          f"CI=[{r['CI_lo']:+.4f},{r['CI_hi']:+.4f}]  "
          f"p={r['p_one_sided']:.4f} {sig}")

print()
print("NOTE: p-values are one-sided (H1: deep > shallow).")
print("      Bootstrap CIs are for the median of the 26 per-claim differences.")
print("      Standard errors are NOT inflated by number of pairs — one datapoint per claim.")

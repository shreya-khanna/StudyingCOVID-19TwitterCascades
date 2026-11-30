"""
analysis_mixed_effects.py  --  Task C: Mixed-effects model
Read-only (no source files modified).
Uses: data/offline_intensity_sample.csv
Fits: composite ~ depth + claim_type, random intercept by claim_number
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sample = pd.read_csv(ROOT / "data" / "offline_intensity_sample.csv")
sample["is_fake"] = (sample["group"] == 1).astype(float)

print(f"Full sample: {len(sample):,} pairs, {sample['claim_number'].nunique()} claims")
print(f"Depth distribution: {sample['depth'].value_counts().sort_index().to_dict()}")
print()

def report_model(label, df):
    n_pairs  = len(df)
    n_claims = df["claim_number"].nunique()
    print("=" * 68)
    print(f"MODEL: {label}")
    print(f"  N pairs = {n_pairs:,},  N claims = {n_claims}")
    print("=" * 68)

    # ------------------------------------------------------------------
    # Mixed-effects: composite ~ depth + is_fake, random intercept claim
    # ------------------------------------------------------------------
    try:
        md = smf.mixedlm(
            "old_composite_intensity ~ depth + is_fake",
            data=df,
            groups=df["claim_number"],
        ).fit(reml=True, method="lbfgs")

        # Extract depth coefficient
        coef_depth = md.params["depth"]
        se_depth   = md.bse["depth"]
        z_depth    = coef_depth / se_depth
        p_depth    = 2 * (1 - stats.norm.cdf(abs(z_depth)))
        ci_lo      = coef_depth - 1.96 * se_depth
        ci_hi      = coef_depth + 1.96 * se_depth

        print(f"  Intercept:         {md.params['Intercept']:.5f}  (SE={md.bse['Intercept']:.5f})")
        print(f"  depth coefficient: {coef_depth:.6f}  SE={se_depth:.6f}  "
              f"z={z_depth:.3f}  p={p_depth:.4f}")
        print(f"  95% CI for depth:  [{ci_lo:.6f}, {ci_hi:.6f}]")
        print(f"  is_fake coef:      {md.params['is_fake']:.5f}  (SE={md.bse['is_fake']:.5f})")
        print(f"  Random intercept var (claim): {md.cov_re.iloc[0,0]:.6f}")
        print(f"  Residual var:                 {md.scale:.6f}")
        print(f"  Log-likelihood: {md.llf:.2f}")
        print()
        return coef_depth, se_depth, p_depth, ci_lo, ci_hi

    except Exception as e:
        print(f"  Model failed: {e}")
        return None, None, None, None, None

# Model A: all depths
r_all = report_model("ALL DEPTHS 1-6", sample)

# Model B: depth 6 removed
sample_no6 = sample[sample["depth"] <= 5].copy()
r_no6 = report_model("DEPTHS 1-5 ONLY (depth-6 removed)", sample_no6)

# ------------------------------------------------------------------
# Also run OLS with cluster-robust SEs for comparison (already done
# in run_comprehensive_analysis.py but with different outcome)
# ------------------------------------------------------------------
print("=" * 68)
print("COMPARISON: Clustered OLS (depth as continuous, claim cluster SE)")
print("=" * 68)
for label2, df2 in [("All depths 1-6", sample), ("Depths 1-5 only", sample_no6)]:
    mod = smf.ols("old_composite_intensity ~ depth + is_fake", data=df2).fit(
        cov_type="cluster", cov_kwds={"groups": df2["claim_number"]}
    )
    coef = mod.params["depth"]
    se   = mod.bse["depth"]
    pval = mod.pvalues["depth"]
    ci   = mod.conf_int().loc["depth"]
    print(f"  {label2}: coef={coef:.6f}, SE={se:.6f}, p={pval:.4f}, 95%CI=[{ci[0]:.6f},{ci[1]:.6f}]")
    print(f"    N={len(df2):,} pairs, {df2['claim_number'].nunique()} claims")

print()
print("NOTE:")
print("  The mixed-effects model treats claims as random. The depth coefficient")
print("  represents the within-cluster linear slope of composite intensity per")
print("  additional hop. A positive coefficient means intensity rises with depth")
print("  on average, but the magnitude is very small relative to between-claim")
print("  variance (random intercept). Check random intercept variance vs residual")
print("  variance — if claim-level variance dominates, post-level depth effects")
print("  are hard to detect without controlling for claim identity.")

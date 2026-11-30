"""Claim-clustered analysis of linguistic features and engagement.

Uses the already-generated parent-child sample from
data/offline_intensity_sample.csv. This is an associational analysis, not a
causal model. Outcomes are split into (1) any engagement and (2) engagement
volume among posts with positive engagement because the outcomes are
zero-inflated and right-skewed.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "offline_intensity_sample.csv"
OUT = ROOT / "data" / "engagement_association_results.csv"


def standardize(df, columns):
    out = df.copy()
    for col in columns:
        sd = out[col].std()
        out[col + "_z"] = (out[col] - out[col].mean()) / sd if sd else 0.0
    return out


def fit_clustered(formula, data, label, outcome, part):
    """Fit OLS/logit with claim-clustered standard errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if part == "any":
            model = smf.logit(formula, data=data).fit(
                disp=False,
                cov_type="cluster",
                cov_kwds={"groups": data["claim_number"]},
            )
        else:
            model = smf.ols(formula, data=data).fit(
                cov_type="cluster",
                cov_kwds={"groups": data["claim_number"]},
            )

    rows = []
    for term in ["semantic_change_z", "child_toxicity_z", "child_negative_emotion_z"]:
        if term not in model.params.index:
            continue
        rows.append({
            "model": label,
            "outcome": outcome,
            "part": part,
            "term": term,
            "coef": model.params[term],
            "cluster_se": model.bse[term],
            "p_value": model.pvalues[term],
            "ci_low": model.conf_int().loc[term, 0],
            "ci_high": model.conf_int().loc[term, 1],
            "n": int(model.nobs),
            "claims": int(data["claim_number"].nunique()),
        })
    return rows, model


def print_model(rows, model, label):
    print(f"\n{label}")
    print(f"  N={int(model.nobs):,}; claims={model.model.data.frame['claim_number'].nunique()}")
    for r in rows:
        sig = "*" if r["p_value"] < 0.05 else "ns"
        print(
            f"  {r['term']:<28} coef={r['coef']:+.4f} "
            f"SE={r['cluster_se']:.4f} p={r['p_value']:.4f} {sig} "
            f"95%CI=[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        )


def main():
    df = pd.read_csv(INPUT)
    df["claim_type"] = df["group"].map({0: "true", 1: "fake"}).fillna("unknown")
    df["is_fake"] = (df["group"] == 1).astype(int)
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").astype(int)
    for col in ["like_count", "retweet_count", "semantic_change", "child_toxicity", "child_negative_emotion"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[
        "claim_number", "depth", "group", "like_count", "retweet_count",
        "semantic_change", "child_toxicity", "child_negative_emotion",
    ]).copy()
    df = standardize(df, ["semantic_change", "child_toxicity", "child_negative_emotion"])

    base = (
        "{outcome} ~ semantic_change_z + child_toxicity_z + "
        "child_negative_emotion_z + C(depth) + is_fake"
    )
    all_rows = []

    for outcome in ["likes", "retweets"]:
        raw = "like_count" if outcome == "likes" else "retweet_count"
        df["any_" + outcome] = (df[raw] > 0).astype(int)
        df["log_" + outcome] = np.log1p(df[raw])

        any_rows, any_model = fit_clustered(
            base.format(outcome="any_" + outcome), df,
            f"{outcome}: probability of any engagement", outcome, "any"
        )
        print_model(any_rows, any_model, f"{outcome.upper()} — ANY ENGAGEMENT")
        all_rows.extend(any_rows)

        positive = df[df[raw] > 0].copy()
        pos_rows, pos_model = fit_clustered(
            base.format(outcome="log_" + outcome), positive,
            f"{outcome}: log volume among engaged posts", outcome, "positive_volume"
        )
        print_model(pos_rows, pos_model, f"{outcome.upper()} — POSITIVE VOLUME ONLY")
        all_rows.extend(pos_rows)

        # Sensitivity model: all posts, log1p outcome. This is not the primary
        # model, but makes the result comparable to the earlier exploratory plots.
        allvol_rows, allvol_model = fit_clustered(
            base.format(outcome="log_" + outcome), df,
            f"{outcome}: log volume across all posts", outcome, "all_log_volume"
        )
        print_model(allvol_rows, allvol_model, f"{outcome.upper()} — LOG1P VOLUME, ALL POSTS (SENSITIVITY)")
        all_rows.extend(allvol_rows)

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT, index=False)
    print(f"\nSaved detailed results to {OUT}")
    print("\nInterpretation: coefficients are the change in outcome per 1 SD increase")
    print("in the linguistic predictor, holding depth and claim type constant;")
    print("standard errors are clustered by claim_number.")
    print("\nSample note: the scored input is a stratified sample across depths, so")
    print("effect sizes describe this analyzed sample and should not be treated as")
    print("population-weighted estimates without a sampling-weighted reanalysis.")


if __name__ == "__main__":
    main()

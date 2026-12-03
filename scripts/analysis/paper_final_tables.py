"""Final paper tables: RQ3 Claim Fixed Effects check + RQ2 Cascade Shape summary.

Writes:
- data/rq3_claim_fe_results.csv
- data/rq2_cascade_summary.csv
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "offline_intensity_sample.csv"
CP_PATH = ROOT / "data" / "claim_propagation" / "claim_propagation.csv"
USER_PATH = ROOT / "data" / "user_information" / "user_information.csv"
CASCADE_PATH = ROOT / "data" / "cascade_shape_metrics.csv"

OUT_RQ3_FE = ROOT / "data" / "rq3_claim_fe_results.csv"
OUT_RQ2 = ROOT / "data" / "rq2_cascade_summary.csv"


def zscore(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0.0


def run_rq3_claim_fe():
    print("=" * 72)
    print("RQ3 ROBUSTNESS: CLAIM FIXED EFFECTS + USER & TIMING CONTROLS")
    print("=" * 72)

    sample = pd.read_csv(SAMPLE_PATH)
    cp = pd.read_csv(CP_PATH, low_memory=False)
    users = pd.read_csv(USER_PATH, low_memory=False)

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")[["claim_number", "create_dt"]]
        .rename(columns={"create_dt": "origin_dt"})
    )
    child_meta = (
        cp_covid[["tweet_id", "claim_number", "tweet_user", "create_dt"]]
        .drop_duplicates("tweet_id")
    )

    df = sample.merge(child_meta, on=["tweet_id", "claim_number"], how="left")
    df = df.merge(origins, on="claim_number", how="left")

    users_clean = users.drop_duplicates("user_id").copy()
    users_clean["user_created_dt"] = pd.to_datetime(users_clean["creation_date"], errors="coerce", utc=True)
    df = df.merge(
        users_clean[["user_id", "follower_count", "following_count", "user_created_dt"]],
        left_on="tweet_user",
        right_on="user_id",
        how="left",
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

    req_cols = [
        "claim_number", "depth", "is_fake", "like_count", "retweet_count",
        "semantic_change", "child_toxicity", "child_negative_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years",
    ]
    df_c = df.dropna(subset=req_cols).copy()
    for col in [
        "semantic_change", "child_toxicity", "child_negative_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years",
    ]:
        df_c[col + "_z"] = zscore(df_c[col])

    base_terms = ["semantic_change_z", "child_toxicity_z", "child_negative_emotion_z"]
    inter_terms = base_terms + [
        "is_fake:semantic_change_z",
        "is_fake:child_toxicity_z",
        "is_fake:child_negative_emotion_z",
    ]

    fe_rhs = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + "
        "acct_age_years_z + C(depth) + C(claim_number)"
    )
    fe_inter_rhs = (
        fe_rhs + " + is_fake:semantic_change_z + is_fake:child_toxicity_z + "
        "is_fake:child_negative_emotion_z"
    )

    rows = []
    for outcome in ["likes", "retweets"]:
        raw = "like_count" if outcome == "likes" else "retweet_count"
        df_c["any_" + outcome] = (df_c[raw] > 0).astype(int)
        df_c["log_" + outcome] = np.log1p(df_c[raw])
        pos = df_c[df_c[raw] > 0].copy()

        for part, sub_df, target in [
            ("any_lpm_fe", df_c, "any_" + outcome),
            ("positive_volume_fe", pos, "log_" + outcome),
        ]:
            for spec, rhs, terms in [
                ("main_fe", fe_rhs, base_terms),
                ("inter_fe", fe_inter_rhs, inter_terms),
            ]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mdl = smf.ols(f"{target} ~ {rhs}", data=sub_df).fit(
                        cov_type="cluster",
                        cov_kwds={"groups": sub_df["claim_number"]},
                    )
                ci = mdl.conf_int()
                print(f"\n[{outcome.upper()} | {part} | {spec}] N={int(mdl.nobs):,}, claims={sub_df['claim_number'].nunique()}")
                for t in terms:
                    if t not in mdl.params.index:
                        continue
                    p = float(mdl.pvalues[t])
                    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
                    print(f"  {t:<32} coef={mdl.params[t]:+.4f} SE={mdl.bse[t]:.4f} p={p:.4g} {sig}")
                    rows.append({
                        "outcome": outcome,
                        "part": part,
                        "spec": spec,
                        "term": t,
                        "coef": float(mdl.params[t]),
                        "cluster_se": float(mdl.bse[t]),
                        "p_value": p,
                        "ci_low": float(ci.loc[t, 0]),
                        "ci_high": float(ci.loc[t, 1]),
                        "n": int(mdl.nobs),
                        "claims": int(sub_df["claim_number"].nunique()),
                    })

    pd.DataFrame(rows).to_csv(OUT_RQ3_FE, index=False)
    print(f"\nSaved RQ3 Claim FE results -> {OUT_RQ3_FE}")


def run_rq2_summary():
    print("\n" + "=" * 72)
    print("RQ2 SUMMARY: COVID-TRUE vs COVID-FAKE CASCADE SHAPE METRICS")
    print("=" * 72)
    df = pd.read_csv(CASCADE_PATH)
    t_df = df[df["claim_type"] == "COVID True"]
    f_df = df[df["claim_type"] == "COVID Fake"]
    print(f"Total claims in cascade_shape_metrics.csv: {len(df)} (True={len(t_df)}, Fake={len(f_df)})")

    metrics = ["size", "max_depth", "max_breadth", "star_ratio", "structural_virality"]
    rows = []
    for m in metrics:
        tv = t_df[m].dropna()
        fv = f_df[m].dropna()
        u_stat, p_val = stats.mannwhitneyu(fv, tv, alternative="two-sided")
        rows.append({
            "metric": m,
            "true_n": len(tv),
            "true_median": float(tv.median()),
            "true_iqr": float(tv.quantile(0.75) - tv.quantile(0.25)),
            "true_mean": float(tv.mean()),
            "fake_n": len(fv),
            "fake_median": float(fv.median()),
            "fake_iqr": float(fv.quantile(0.75) - fv.quantile(0.25)),
            "fake_mean": float(fv.mean()),
            "mann_whitney_u": float(u_stat),
            "p_value": float(p_val),
        })
        print(
            f"  {m:<20} True med={tv.median():.3f} (IQR={tv.quantile(0.75)-tv.quantile(0.25):.3f}) | "
            f"Fake med={fv.median():.3f} (IQR={fv.quantile(0.75)-fv.quantile(0.25):.3f}) | "
            f"U={u_stat:.1f}, p={p_val:.4f}"
        )

    pd.DataFrame(rows).to_csv(OUT_RQ2, index=False)
    print(f"\nSaved RQ2 summary -> {OUT_RQ2}")


def main():
    run_rq3_claim_fe()
    run_rq2_summary()


if __name__ == "__main__":
    main()

"""Verify reviewer-flagged statistical checks:
1. Simple slopes (Fake vs True separately) + text length control in RQ3.
2. True ancestor-traced origin_semantic_drift (following parent_id to depth 0).
3. Branching vs Star-Like toxicity controlling for cascade size (log1p(size)).
"""
from pathlib import Path
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "offline_intensity_sample.csv"
CP_PATH = ROOT / "data" / "claim_propagation" / "claim_propagation.csv"
USER_PATH = ROOT / "data" / "user_information" / "user_information.csv"
STRUCT_PATH = ROOT / "data" / "cascade_structure_types.csv"
EMB_CACHE = ROOT / "data" / "cache" / "embeddings_MiniLM.pkl"
VAD_CACHE = ROOT / "data" / "cache" / "vader_scores.pkl"


def zscore(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0.0


def check_simple_slopes(sample, cp, users):
    print("=" * 72)
    print("1. SIMPLE SLOPES (FAKE vs TRUE) + TEXT LENGTH CONTROL IN RQ3")
    print("=" * 72)
    with open(VAD_CACHE, "rb") as f:
        vad_cache = pickle.load(f)

    df = sample.copy()
    df["child_positive_emotion"] = [
        float(vad_cache.get(str(t), {}).get("pos", np.nan)) for t in df["child_text"].fillna("")
    ]
    df["log_text_len"] = np.log1p(df["child_text"].fillna("").astype(str).str.len())

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")[["claim_number", "create_dt"]]
        .rename(columns={"create_dt": "origin_dt"})
    )
    child_meta = cp_covid[["tweet_id", "claim_number", "tweet_user", "create_dt"]].drop_duplicates("tweet_id")
    users_clean = users.drop_duplicates("user_id")[["user_id", "follower_count", "following_count", "creation_date"]].copy()
    users_clean["user_created_dt"] = pd.to_datetime(users_clean["creation_date"], errors="coerce", utc=True)

    df = (
        df.merge(child_meta, on=["tweet_id", "claim_number"], how="left")
        .merge(origins, on="claim_number", how="left")
        .merge(users_clean, left_on="tweet_user", right_on="user_id", how="left")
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

    req = [
        "claim_number", "depth", "is_fake", "like_count", "retweet_count",
        "semantic_change", "child_toxicity", "child_negative_emotion", "child_positive_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years", "log_text_len",
    ]
    df_c = df.dropna(subset=req).copy()
    for col in [
        "semantic_change", "child_toxicity", "child_negative_emotion", "child_positive_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years", "log_text_len",
    ]:
        df_c[col + "_z"] = zscore(df_c[col])

    # First: pooled Claim-FE with text length control
    rhs_pool = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + child_positive_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + acct_age_years_z + log_text_len_z + "
        "C(depth) + C(claim_number) + "
        "is_fake:semantic_change_z + is_fake:child_toxicity_z + "
        "is_fake:child_negative_emotion_z + is_fake:child_positive_emotion_z"
    )
    df_c["any_likes"] = (df_c["like_count"] > 0).astype(int)
    df_c["any_retweets"] = (df_c["retweet_count"] > 0).astype(int)
    df_c["log_likes"] = np.log1p(df_c["like_count"])
    df_c["log_retweets"] = np.log1p(df_c["retweet_count"])

    print("\n--- Pooled Claim-FE WITH log_text_len_z ---")
    for name, sub, target in [
        ("any_likes", df_c, "any_likes"),
        ("log_likes>0", df_c[df_c["like_count"] > 0], "log_likes"),
        ("any_retweets", df_c, "any_retweets"),
        ("log_retweets>0", df_c[df_c["retweet_count"] > 0], "log_retweets"),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.ols(f"{target} ~ {rhs_pool}", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["claim_number"]}
            )
        print(f"  [{name}] sem={m.params['semantic_change_z']:+.4f} (p={m.pvalues['semantic_change_z']:.4f}), "
              f"tox={m.params['child_toxicity_z']:+.4f} (p={m.pvalues['child_toxicity_z']:.4f}), "
              f"neg={m.params['child_negative_emotion_z']:+.4f} (p={m.pvalues['child_negative_emotion_z']:.4f}), "
              f"fake*sem={m.params['is_fake:semantic_change_z']:+.4f} (p={m.pvalues['is_fake:semantic_change_z']:.4f}), "
              f"fake*neg={m.params['is_fake:child_negative_emotion_z']:+.4f} (p={m.pvalues['is_fake:child_negative_emotion_z']:.4f})")

    # Second: Simple slopes separately for COVID True (is_fake=0) and COVID Fake (is_fake=1)
    rhs_sub = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + child_positive_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + acct_age_years_z + log_text_len_z + "
        "C(depth) + C(claim_number)"
    )
    print("\n--- Simple Slopes (Separate Claim-FE Models for True vs Fake) ---")
    for grp_lbl, grp_val in [("COVID True", 0), ("COVID Fake", 1)]:
        g = df_c[df_c["is_fake"] == grp_val].copy()
        for name, sub, target in [
            ("any_likes", g, "any_likes"),
            ("log_likes>0", g[g["like_count"] > 0], "log_likes"),
            ("any_retweets", g, "any_retweets"),
            ("log_retweets>0", g[g["retweet_count"] > 0], "log_retweets"),
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.ols(f"{target} ~ {rhs_sub}", data=sub).fit(
                    cov_type="cluster", cov_kwds={"groups": sub["claim_number"]}
                )
            print(f"  [{grp_lbl} | {name:<14}] N={int(m.nobs):,} "
                  f"sem={m.params['semantic_change_z']:+.4f} (SE={m.bse['semantic_change_z']:.4f}, p={m.pvalues['semantic_change_z']:.4f}) | "
                  f"tox={m.params['child_toxicity_z']:+.4f} (SE={m.bse['child_toxicity_z']:.4f}, p={m.pvalues['child_toxicity_z']:.4f}) | "
                  f"neg={m.params['child_negative_emotion_z']:+.4f} (SE={m.bse['child_negative_emotion_z']:.4f}, p={m.pvalues['child_negative_emotion_z']:.4f})")


def check_ancestor_origin_drift(sample, cp):
    print("\n" + "=" * 72)
    print("2. TRUE ANCESTOR-TRACED ORIGIN SEMANTIC DRIFT")
    print("=" * 72)
    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["tweet_id_int"] = pd.to_numeric(cp_covid["tweet_id"], errors="coerce")
    cp_covid["parent_id_int"] = pd.to_numeric(cp_covid["parent_id"], errors="coerce").fillna(0).astype(int)
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)

    parent_map = dict(zip(cp_covid["tweet_id_int"], cp_covid["parent_id_int"]))
    text_map = dict(zip(cp_covid["tweet_id_int"], cp_covid["post_text"].fillna("").astype(str)))

    def find_root(tid):
        cur = tid
        for _ in range(15):
            pid = parent_map.get(cur, 0)
            if pid == 0 or pid not in parent_map:
                return cur
            cur = pid
        return cur

    with open(EMB_CACHE, "rb") as f:
        emb_cache = pickle.load(f)

    df = sample.copy()
    df["root_id"] = [find_root(int(tid)) for tid in df["tweet_id"]]
    df["root_text"] = [text_map.get(rid, "") for rid in df["root_id"]]
    df["child_text"] = df["child_text"].fillna("").astype(str)

    missing = [t for t in set(df["root_text"]).union(set(df["child_text"])) if t and t not in emb_cache]
    print(f"Unique root_ids in sample: {df['root_id'].nunique()} (claims: {df['claim_number'].nunique()}), missing from emb cache: {len(missing)}")
    if missing:
        from sentence_transformers import SentenceTransformer
        mdl = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = mdl.encode(missing, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        for t, v in zip(missing, vecs):
            emb_cache[t] = v

    drifts = []
    for rt, ct in zip(df["root_text"], df["child_text"]):
        re, ce = emb_cache.get(rt), emb_cache.get(ct)
        if re is not None and ce is not None:
            rn = re / (np.linalg.norm(re) + 1e-12)
            cn = ce / (np.linalg.norm(ce) + 1e-12)
            drifts.append(float(1.0 - np.dot(rn, cn)))
        else:
            drifts.append(np.nan)
    df["ancestor_origin_drift"] = drifts
    df["is_fake"] = (df["group"] == 1).astype(int)

    max_d = df.groupby("claim_number")["depth"].max()
    deep_claims = max_d[max_d >= 4].index
    sub = df[df["claim_number"].isin(deep_claims)]
    sh = sub[sub["depth"].isin([1, 2])].groupby("claim_number")["ancestor_origin_drift"].mean()
    dp = sub[sub["depth"].isin([4, 5, 6])].groupby("claim_number")["ancestor_origin_drift"].mean()
    both = pd.concat([sh.rename("shallow"), dp.rename("deep")], axis=1).dropna()
    w_stat, p_val = stats.wilcoxon(both["deep"], both["shallow"], alternative="greater")
    print(f"Ancestor-traced Wilcoxon (n={len(both)}): shallow med={both['shallow'].median():.4f}, deep med={both['deep'].median():.4f}, p={p_val:.4g}")

    for lbl, d_sub in [("D1-6", df), ("D1-5", df[df["depth"] <= 5])]:
        clean = d_sub.dropna(subset=["ancestor_origin_drift", "depth", "is_fake", "claim_number"])
        m = smf.ols("ancestor_origin_drift ~ depth + is_fake", data=clean).fit(
            cov_type="cluster", cov_kwds={"groups": clean["claim_number"]}
        )
        print(f"  Clustered OLS [{lbl}]: depth_coef={m.params['depth']:+.5f}, SE={m.bse['depth']:.5f}, p={m.pvalues['depth']:.4f}")


def check_structure_size_control():
    print("\n" + "=" * 72)
    print("3. BRANCHING vs STAR-LIKE TOXICITY CONTROLLING FOR CASCADE SIZE")
    print("=" * 72)
    df = pd.read_csv(STRUCT_PATH)
    sub = df[df["structure_type"].isin(["Star-Like (Broadcast)", "Branching (Multi-Hop)"])].dropna(subset=["mean_toxicity", "size"]).copy()
    sub["is_branching"] = (sub["structure_type"] == "Branching (Multi-Hop)").astype(int)
    sub["log_size"] = np.log1p(sub["size"])
    m1 = smf.ols("mean_toxicity ~ is_branching", data=sub).fit()
    m2 = smf.ols("mean_toxicity ~ is_branching + log_size", data=sub).fit()
    print(f"  N={len(sub)} claims | Unadjusted is_branching={m1.params['is_branching']:+.4f} (p={m1.pvalues['is_branching']:.4f})")
    print(f"  Controlling for log(size): is_branching={m2.params['is_branching']:+.4f} (p={m2.pvalues['is_branching']:.4f}), log_size={m2.params['log_size']:+.4f} (p={m2.pvalues['log_size']:.4f})")


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    cp = pd.read_csv(CP_PATH, low_memory=False)
    users = pd.read_csv(USER_PATH, low_memory=False)
    check_simple_slopes(sample, cp, users)
    check_ancestor_origin_drift(sample, cp)
    check_structure_size_control()


if __name__ == "__main__":
    main()

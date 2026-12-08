"""Compute full RQ3 simple-slope table with BH-FDR & Holm corrections,
plus within-claim random baseline and 25-vs-26 claim check.
"""
from pathlib import Path
import pickle
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "offline_intensity_sample.csv"
CP_PATH = ROOT / "data" / "claim_propagation" / "claim_propagation.csv"
USER_PATH = ROOT / "data" / "user_information" / "user_information.csv"
VAD_CACHE = ROOT / "data" / "cache" / "vader_scores.pkl"
EMB_CACHE = ROOT / "data" / "cache" / "embeddings_MiniLM.pkl"
OUT_FULL = ROOT / "data" / "rq3_full_appendix_table.csv"


def zscore(s):
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0.0


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    cp = pd.read_csv(CP_PATH, low_memory=False)
    users = pd.read_csv(USER_PATH, low_memory=False)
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

    df_c["any_likes"] = (df_c["like_count"] > 0).astype(int)
    df_c["any_retweets"] = (df_c["retweet_count"] > 0).astype(int)
    df_c["log_likes"] = np.log1p(df_c["like_count"])
    df_c["log_retweets"] = np.log1p(df_c["retweet_count"])

    rhs = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + child_positive_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + acct_age_years_z + log_text_len_z + "
        "C(depth) + C(claim_number)"
    )
    terms = ["semantic_change_z", "child_toxicity_z", "child_negative_emotion_z", "child_positive_emotion_z"]

    rows = []
    for grp_lbl, grp_val in [("COVID True", 0), ("COVID Fake", 1)]:
        g = df_c[df_c["is_fake"] == grp_val].copy()
        for out_lbl, sub, target in [
            ("Any Like", g, "any_likes"),
            ("Log Likes (>0)", g[g["like_count"] > 0], "log_likes"),
            ("Any Retweet", g, "any_retweets"),
            ("Log RTs (>0)", g[g["retweet_count"] > 0], "log_retweets"),
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.ols(f"{target} ~ {rhs}", data=sub).fit(
                    cov_type="cluster", cov_kwds={"groups": sub["claim_number"]}
                )
            for t in terms:
                rows.append({
                    "group": grp_lbl,
                    "outcome": out_lbl,
                    "term": t,
                    "coef": float(m.params[t]),
                    "se": float(m.bse[t]),
                    "p_raw": float(m.pvalues[t]),
                    "n": int(m.nobs),
                    "claims": int(sub["claim_number"].nunique()),
                })

    res = pd.DataFrame(rows)
    res["p_fdr"] = multipletests(res["p_raw"], method="fdr_bh")[1]
    res["p_holm"] = multipletests(res["p_raw"], method="holm")[1]
    res.to_csv(OUT_FULL, index=False)
    print(res.to_string(index=False))

    # Within-claim random baseline
    with open(EMB_CACHE, "rb") as f:
        emb_cache = pickle.load(f)
    rng = np.random.default_rng(42)
    within_dists = []
    for cid, grp in sample.groupby("claim_number"):
        texts = [t for t in grp["child_text"].dropna().unique() if t in emb_cache]
        if len(texts) < 2:
            continue
        for _ in range(min(20, len(texts))):
            a, b = rng.choice(texts, size=2, replace=False)
            ea, eb = emb_cache[a], emb_cache[b]
            ea_n = ea / (np.linalg.norm(ea) + 1e-12)
            eb_n = eb / (np.linalg.norm(eb) + 1e-12)
            within_dists.append(float(1.0 - np.dot(ea_n, eb_n)))
    print(f"\nWithin-claim random pair distance: mean={np.mean(within_dists):.4f}, median={np.median(within_dists):.4f}")

    # 25 vs 26 check
    cp_covid["tweet_id_int"] = pd.to_numeric(cp_covid["tweet_id"], errors="coerce")
    cp_covid["parent_id_int"] = pd.to_numeric(cp_covid["parent_id"], errors="coerce").fillna(0).astype(int)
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
    sample["root_id"] = [find_root(int(tid)) for tid in sample["tweet_id"]]
    sample["has_root_emb"] = [text_map.get(r, "") in emb_cache for r in sample["root_id"]]
    max_d = sample.groupby("claim_number")["depth"].max()
    deep_c = max_d[max_d >= 4].index
    for cid in deep_c:
        sub_c = sample[sample["claim_number"] == cid]
        d12 = sub_c[sub_c["depth"].isin([1, 2])]["has_root_emb"].sum()
        d46 = sub_c[sub_c["depth"].isin([4, 5, 6])]["has_root_emb"].sum()
        if d12 == 0 or d46 == 0:
            print(f"Claim {cid} dropped from ancestor Wilcoxon: d1-2_count={d12}, d4-6_count={d46}")


if __name__ == "__main__":
    main()

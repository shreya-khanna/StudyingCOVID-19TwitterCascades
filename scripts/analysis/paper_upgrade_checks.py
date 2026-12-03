"""Upgraded robustness and scope checks for the final paper.

Runs three targeted checks on the existing FibVID analysis:
1. RQ3 Engagement models with user controls (followers, following/follower ratio,
   account age) and timing controls (hours since origin), plus is_fake interactions.
2. RQ1 Origin-to-child linguistic drift (semantic distance and toxicity/emotion
   deltas relative to the depth-0 origin tweet, not just immediate parent).
3. Dataset scope summary comparing COVID (groups 0, 1) vs Non-COVID (groups 2, 3).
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
EMB_CACHE = ROOT / "data" / "cache" / "embeddings_MiniLM.pkl"
TOX_CACHE = ROOT / "data" / "cache" / "toxicity_toxicbert.pkl"
VAD_CACHE = ROOT / "data" / "cache" / "vader_scores.pkl"

OUT_RQ3 = ROOT / "data" / "engagement_controlled_results.csv"
OUT_RQ1 = ROOT / "data" / "origin_drift_results.csv"


def zscore(series):
    sd = series.std()
    return (series - series.mean()) / sd if sd and not np.isnan(sd) else series * 0.0


def fit_clustered(formula, data, label, outcome, part, terms):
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
    ci = model.conf_int()
    for term in terms:
        if term not in model.params.index:
            continue
        rows.append({
            "model": label,
            "outcome": outcome,
            "part": part,
            "term": term,
            "coef": float(model.params[term]),
            "cluster_se": float(model.bse[term]),
            "p_value": float(model.pvalues[term]),
            "ci_low": float(ci.loc[term, 0]),
            "ci_high": float(ci.loc[term, 1]),
            "n": int(model.nobs),
            "claims": int(data["claim_number"].nunique()),
        })
    return rows


def run_rq3_controlled(sample, cp, users):
    print("=" * 72)
    print("CHECK 1: RQ3 ENGAGEMENT MODELS WITH USER & TIMING CONTROLS")
    print("=" * 72)

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    # Origin timestamp per claim
    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")
        [["claim_number", "create_dt"]]
        .rename(columns={"create_dt": "origin_dt"})
    )

    # Child user & timestamp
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

    n_total = len(df)
    n_with_user = df["follower_count"].notna().sum()
    n_with_time = (df["create_dt"].notna() & df["origin_dt"].notna()).sum()
    print(f"Sample rows: {n_total:,} | Matched user info: {n_with_user:,} ({n_with_user/n_total*100:.1f}%) | Matched timestamps: {n_with_time:,}")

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
    print(f"Complete-case N for controlled models: {len(df_c):,} across {df_c['claim_number'].nunique()} claims")

    for col in [
        "semantic_change", "child_toxicity", "child_negative_emotion",
        "log_followers", "log_ff_ratio", "log_hours_since_origin", "acct_age_years",
    ]:
        df_c[col + "_z"] = zscore(df_c[col])

    ctrl_terms = [
        "semantic_change_z", "child_toxicity_z", "child_negative_emotion_z",
        "log_followers_z", "log_ff_ratio_z", "log_hours_since_origin_z",
        "acct_age_years_z", "is_fake",
    ]
    inter_terms = ctrl_terms + [
        "is_fake:semantic_change_z",
        "is_fake:child_toxicity_z",
        "is_fake:child_negative_emotion_z",
    ]

    ctrl_rhs = (
        "semantic_change_z + child_toxicity_z + child_negative_emotion_z + "
        "log_followers_z + log_ff_ratio_z + log_hours_since_origin_z + "
        "acct_age_years_z + C(depth) + is_fake"
    )
    inter_rhs = (
        ctrl_rhs + " + is_fake:semantic_change_z + is_fake:child_toxicity_z + "
        "is_fake:child_negative_emotion_z"
    )

    all_rows = []
    for outcome in ["likes", "retweets"]:
        raw = "like_count" if outcome == "likes" else "retweet_count"
        df_c["any_" + outcome] = (df_c[raw] > 0).astype(int)
        df_c["log_" + outcome] = np.log1p(df_c[raw])
        pos = df_c[df_c[raw] > 0].copy()

        for part, sub_df, target in [
            ("any", df_c, "any_" + outcome),
            ("positive_volume", pos, "log_" + outcome),
        ]:
            rows_ctrl = fit_clustered(
                f"{target} ~ {ctrl_rhs}", sub_df,
                f"{outcome}_{part}_controlled", outcome, part, ctrl_terms,
            )
            all_rows.extend(rows_ctrl)
            print(f"\n[{outcome.upper()} | {part} | Controlled]")
            for r in rows_ctrl:
                sig = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else "ns"))
                print(f"  {r['term']:<32} coef={r['coef']:+.4f} SE={r['cluster_se']:.4f} p={r['p_value']:.4g} {sig}")

            rows_inter = fit_clustered(
                f"{target} ~ {inter_rhs}", sub_df,
                f"{outcome}_{part}_interactions", outcome, part, inter_terms,
            )
            all_rows.extend(rows_inter)
            print(f"[{outcome.upper()} | {part} | Interaction terms]")
            for r in rows_inter:
                if "is_fake:" in r["term"]:
                    sig = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else "ns"))
                    print(f"  {r['term']:<32} coef={r['coef']:+.4f} SE={r['cluster_se']:.4f} p={r['p_value']:.4g} {sig}")

    pd.DataFrame(all_rows).to_csv(OUT_RQ3, index=False)
    print(f"\nSaved controlled RQ3 results -> {OUT_RQ3}")


def run_rq1_origin_drift(sample, cp):
    print("\n" + "=" * 72)
    print("CHECK 2: RQ1 ORIGIN-TO-CHILD LINGUISTIC DRIFT")
    print("=" * 72)

    with open(EMB_CACHE, "rb") as f:
        emb_cache = pickle.load(f)
    with open(TOX_CACHE, "rb") as f:
        tox_cache = pickle.load(f)
    with open(VAD_CACHE, "rb") as f:
        vad_cache = pickle.load(f)

    cp_covid = cp[cp["group"].isin([0, 1])].copy()
    cp_covid["depth"] = pd.to_numeric(cp_covid["depth"], errors="coerce").fillna(0).astype(int)
    cp_covid["create_dt"] = pd.to_datetime(cp_covid["create_date"], errors="coerce", utc=True)

    origins = (
        cp_covid[cp_covid["depth"] == 0]
        .sort_values(["claim_number", "create_dt"])
        .drop_duplicates("claim_number")
        [["claim_number", "post_text"]]
        .rename(columns={"post_text": "origin_text"})
    )

    df = sample.merge(origins, on="claim_number", how="left")
    df["origin_text"] = df["origin_text"].fillna("").astype(str)
    df["child_text"] = df["child_text"].fillna("").astype(str)

    missing_emb = [t for t in set(df["origin_text"]).union(set(df["child_text"])) if t and t not in emb_cache]
    missing_tox = [t for t in set(df["origin_text"]).union(set(df["child_text"])) if t and t not in tox_cache]
    missing_vad = [t for t in set(df["origin_text"]).union(set(df["child_text"])) if t and t not in vad_cache]
    print(f"Missing from caches -> emb: {len(missing_emb)}, tox: {len(missing_tox)}, vader: {len(missing_vad)}")

    if missing_emb:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = model.encode(missing_emb, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        for t, v in zip(missing_emb, vecs):
            emb_cache[t] = v

    if missing_tox:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
        mdl = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
        mdl.eval()
        labels = [mdl.config.id2label[i] for i in range(mdl.config.num_labels)]
        for i in range(0, len(missing_tox), 32):
            batch = missing_tox[i:i+32]
            enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                probs = torch.sigmoid(mdl(**enc).logits).numpy()
            for t, p in zip(batch, probs):
                tox_cache[t] = dict(zip(labels, p.tolist()))

    if missing_vad:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        for t in missing_vad:
            vad_cache[t] = sia.polarity_scores(t)

    def get_emb(t):
        return emb_cache.get(t)

    def get_tox(t):
        d = tox_cache.get(t)
        return float(d.get("toxicity", 0.0)) if isinstance(d, dict) else np.nan

    def get_neg(t):
        d = vad_cache.get(t)
        return float(d.get("neg", 0.0)) if isinstance(d, dict) else np.nan

    sem_dist = []
    orig_tox = []
    orig_neg = []
    for o_txt, c_txt in zip(df["origin_text"], df["child_text"]):
        oe = get_emb(o_txt)
        ce = get_emb(c_txt)
        if oe is not None and ce is not None:
            oe_n = oe / (np.linalg.norm(oe) + 1e-12)
            ce_n = ce / (np.linalg.norm(ce) + 1e-12)
            sem_dist.append(float(1.0 - np.dot(oe_n, ce_n)))
        else:
            sem_dist.append(np.nan)
        orig_tox.append(get_tox(o_txt))
        orig_neg.append(get_neg(o_txt))

    df["origin_semantic_drift"] = sem_dist
    df["origin_toxicity"] = orig_tox
    df["origin_negative_emotion"] = orig_neg
    df["origin_signed_tox_delta"] = df["child_toxicity"] - df["origin_toxicity"]
    df["origin_signed_neg_delta"] = df["child_negative_emotion"] - df["origin_negative_emotion"]
    df["is_fake"] = (df["group"] == 1).astype(int)

    print("\nMean origin-to-child metrics by depth:")
    depth_tbl = (
        df.groupby("depth")
        .agg(
            n_pairs=("tweet_id", "count"),
            n_claims=("claim_number", "nunique"),
            origin_sem_drift=("origin_semantic_drift", "mean"),
            origin_tox_delta=("origin_signed_tox_delta", "mean"),
            origin_neg_delta=("origin_signed_neg_delta", "mean"),
        )
        .reset_index()
    )
    print(depth_tbl.to_string(index=False))

    # Claim-level paired test: shallow (1-2) vs deep (4-6) for claims reaching depth >= 4
    max_d = df.groupby("claim_number")["depth"].max()
    deep_claims = max_d[max_d >= 4].index
    sub = df[df["claim_number"].isin(deep_claims)].copy()

    rows = []
    print(f"\nClaim-level Wilcoxon (depths 1-2 vs 4-6, n={len(deep_claims)} claims reaching depth>=4):")
    for metric in ["origin_semantic_drift", "origin_signed_tox_delta", "origin_signed_neg_delta"]:
        sh = sub[sub["depth"].isin([1, 2])].groupby("claim_number")[metric].mean()
        dp = sub[sub["depth"].isin([4, 5, 6])].groupby("claim_number")[metric].mean()
        both = pd.concat([sh.rename("shallow"), dp.rename("deep")], axis=1).dropna()
        diff = both["deep"] - both["shallow"]
        w_stat, p_val = stats.wilcoxon(both["deep"], both["shallow"], alternative="greater")
        print(
            f"  {metric:<25} n={len(both)} med_shallow={both['shallow'].median():+.4f} "
            f"med_deep={both['deep'].median():+.4f} med_diff={diff.median():+.4f} p(1-sided)={p_val:.4f}"
        )
        rows.append({
            "test": "wilcoxon_claim_level",
            "metric": metric,
            "n_claims": len(both),
            "med_shallow": float(both["shallow"].median()),
            "med_deep": float(both["deep"].median()),
            "med_diff": float(diff.median()),
            "p_value": float(p_val),
        })

    # Claim-clustered OLS across depths 1-6 and 1-5
    print("\nClaim-clustered OLS (metric ~ depth + is_fake):")
    for scope_name, d_sub in [("depths_1_6", df), ("depths_1_5", df[df["depth"] <= 5])]:
        for metric in ["origin_semantic_drift", "origin_signed_tox_delta", "origin_signed_neg_delta"]:
            clean = d_sub.dropna(subset=[metric, "depth", "is_fake", "claim_number"])
            mdl = smf.ols(f"{metric} ~ depth + is_fake", data=clean).fit(
                cov_type="cluster", cov_kwds={"groups": clean["claim_number"]}
            )
            print(
                f"  [{scope_name}] {metric:<25} depth_coef={mdl.params['depth']:+.5f} "
                f"SE={mdl.bse['depth']:.5f} p={mdl.pvalues['depth']:.4f}"
            )
            rows.append({
                "test": f"clustered_ols_{scope_name}",
                "metric": metric,
                "n_claims": int(clean["claim_number"].nunique()),
                "depth_coef": float(mdl.params["depth"]),
                "cluster_se": float(mdl.bse["depth"]),
                "p_value": float(mdl.pvalues["depth"]),
            })

    pd.DataFrame(rows).to_csv(OUT_RQ1, index=False)
    print(f"\nSaved origin-drift RQ1 results -> {OUT_RQ1}")


def run_scope_summary(cp):
    print("\n" + "=" * 72)
    print("CHECK 3: FULL FIBVID SCOPE SUMMARY (COVID vs NON-COVID)")
    print("=" * 72)
    cp = cp.copy()
    cp["depth"] = pd.to_numeric(cp["depth"], errors="coerce").fillna(0).astype(int)
    cp["like_count"] = pd.to_numeric(cp["like_count"], errors="coerce").fillna(0)
    cp["retweet_count"] = pd.to_numeric(cp["retweet_count"], errors="coerce").fillna(0)
    labels = {0: "COVID True", 1: "COVID Fake", 2: "Non-COVID True", 3: "Non-COVID Fake"}
    cp["group_label"] = cp["group"].map(labels)

    for grp in [0, 1, 2, 3]:
        sub = cp[cp["group"] == grp]
        non_orig = sub[sub["depth"] >= 1]
        claim_max_d = sub.groupby("claim_number")["depth"].max()
        n_claims = sub["claim_number"].nunique()
        n_deep4 = int((claim_max_d >= 4).sum())
        max_d = int(claim_max_d.max()) if len(claim_max_d) else 0
        print(
            f"  Group {grp} ({labels[grp]:<14}): {n_claims:>3} claims | "
            f"{len(non_orig):>6,} non-origin posts | max_depth={max_d} | "
            f"claims_reaching_d>=4={n_deep4:>2} | "
            f"median_likes={non_orig['like_count'].median():.0f} | "
            f"median_rts={non_orig['retweet_count'].median():.0f}"
        )


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    cp = pd.read_csv(CP_PATH, low_memory=False)
    users = pd.read_csv(USER_PATH, low_memory=False)

    run_rq3_controlled(sample, cp, users)
    run_rq1_origin_drift(sample, cp)
    run_scope_summary(cp)


if __name__ == "__main__":
    main()

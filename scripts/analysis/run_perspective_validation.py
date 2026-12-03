"""Score a stratified subset (or full sample) with Google Perspective API.

Uses time.sleep(1.1) between requests to respect the 60 RPM rate limit,
supports incremental resume via data/perspective_scores.jsonl, and computes
convergent validity (Pearson/Spearman correlations) against Toxic-BERT.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "offline_intensity_sample.csv"
SCORES_JSONL = ROOT / "data" / "perspective_scores.jsonl"
ERRORS_JSONL = ROOT / "data" / "perspective_errors.jsonl"
OUT_CORR = ROOT / "data" / "perspective_validation_correlations.csv"

API_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze?key={key}"
ATTRIBUTES = [
    "TOXICITY",
    "SEVERE_TOXICITY",
    "IDENTITY_ATTACK",
    "INSULT",
    "PROFANITY",
    "THREAT",
]
SLEEP_SECONDS = 1.1


def load_api_key() -> str:
    env_path = ROOT / ".env"
    env_vars = {}
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env_vars[k.strip()] = v.strip().strip("'\"")
    key = os.environ.get("PERSPECTIVE_API_KEY") or env_vars.get("PERSPECTIVE_API_KEY", "")
    if not key:
        raise RuntimeError("PERSPECTIVE_API_KEY not found in environment or .env")
    return key


def analyze_text(text: str, api_key: str) -> dict:
    payload = {
        "comment": {"text": text},
        "languages": ["en"],
        "requestedAttributes": {attr: {} for attr in ATTRIBUTES},
    }
    req = urllib.request.Request(
        API_URL.format(key=api_key),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return {
        attr: float(data["summaryScore"]["value"])
        for attr, data in res.get("attributeScores", {}).items()
    }


def load_existing_ids(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[str(obj["tweet_id"])] = obj
    return out


def build_stratified_queue(limit: int, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_PATH)
    df["tweet_id_str"] = df["tweet_id"].astype(str)
    unique_children = df.drop_duplicates("tweet_id_str").copy()
    unique_children["child_text"] = unique_children["child_text"].fillna("").astype(str).str.strip()
    unique_children = unique_children[unique_children["child_text"].str.len() > 3].copy()

    if limit <= 0 or limit >= len(unique_children):
        return unique_children

    # Stratified sample across (depth, claim_type)
    groups = list(unique_children.groupby(["depth", "claim_type"], sort=False))
    per_stratum = max(1, limit // max(1, len(groups)))
    parts = [g.sample(n=min(len(g), per_stratum), random_state=seed) for _, g in groups]
    sampled = pd.concat(parts, ignore_index=True) if parts else unique_children.head(0).copy()
    if len(sampled) < limit:
        remaining = unique_children[~unique_children["tweet_id_str"].isin(sampled["tweet_id_str"])]
        extra = remaining.sample(n=min(len(remaining), limit - len(sampled)), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)
    return sampled.head(limit).reset_index(drop=True)


def compute_validation(scores_map: dict):
    df = pd.read_csv(SAMPLE_PATH)
    df["tweet_id_str"] = df["tweet_id"].astype(str)
    scored_rows = []
    for _, row in df.drop_duplicates("tweet_id_str").iterrows():
        rec = scores_map.get(row["tweet_id_str"])
        if not rec:
            continue
        s = rec["scores"]
        scored_rows.append({
            "tweet_id": row["tweet_id_str"],
            "claim_number": row["claim_number"],
            "claim_type": row["claim_type"],
            "depth": row["depth"],
            "tb_toxicity": row["child_toxicity"],
            "tb_harassment": row["child_harassment"],
            "tb_hate": row["child_hate"],
            "tb_violence": row["child_violence"],
            "tb_profanity": row["child_profanity"],
            "p_toxicity": s.get("TOXICITY", np.nan),
            "p_severe_toxicity": s.get("SEVERE_TOXICITY", np.nan),
            "p_insult": s.get("INSULT", np.nan),
            "p_profanity": s.get("PROFANITY", np.nan),
            "p_threat": s.get("THREAT", np.nan),
            "p_identity_attack": s.get("IDENTITY_ATTACK", np.nan),
        })

    vdf = pd.DataFrame(scored_rows)
    if len(vdf) < 10:
        print(f"Only {len(vdf)} scored rows; skipping correlation summary.")
        return

    pairs = [
        ("tb_toxicity", "p_toxicity", "Toxicity"),
        ("tb_harassment", "p_insult", "Harassment vs Insult"),
        ("tb_profanity", "p_profanity", "Profanity"),
        ("tb_violence", "p_threat", "Violence vs Threat"),
        ("tb_hate", "p_identity_attack", "Hate vs Identity Attack"),
    ]
    corr_rows = []
    print(f"\nConvergent Validity: Toxic-BERT vs. Perspective API (N = {len(vdf)})")
    for tb_col, p_col, label in pairs:
        sub = vdf[[tb_col, p_col]].dropna()
        r_p, p_p = stats.pearsonr(sub[tb_col], sub[p_col])
        r_s, p_s = stats.spearmanr(sub[tb_col], sub[p_col])
        print(f"  {label:<26} Pearson r={r_p:.4f} (p={p_p:.2e}) | Spearman rho={r_s:.4f} (p={p_s:.2e})")
        corr_rows.append({
            "dimension": label,
            "n": len(sub),
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "spearman_rho": float(r_s),
            "spearman_p": float(p_s),
            "tb_mean": float(sub[tb_col].mean()),
            "perspective_mean": float(sub[p_col].mean()),
        })

    # Depth check on Perspective TOXICITY
    shallow = vdf[vdf["depth"].isin([1, 2])]["p_toxicity"].dropna()
    deep = vdf[vdf["depth"].isin([4, 5, 6])]["p_toxicity"].dropna()
    if len(shallow) > 5 and len(deep) > 5:
        u_stat, u_p = stats.mannwhitneyu(deep, shallow, alternative="two-sided")
        print(
            f"  Perspective TOXICITY depth check: shallow(1-2) mean={shallow.mean():.4f} (n={len(shallow)}) "
            f"vs deep(4-6) mean={deep.mean():.4f} (n={len(deep)}), Mann-Whitney p={u_p:.4f}"
        )

    pd.DataFrame(corr_rows).to_csv(OUT_CORR, index=False)
    print(f"Saved validation correlations -> {OUT_CORR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300, help="Number of unique texts to score (0 = all)")
    parser.add_argument("--test", action="store_true", help="Run 3-text connectivity test only")
    args = parser.parse_args()

    api_key = load_api_key()

    if args.test:
        for txt in [
            "Thank you for sharing this research.",
            "You are completely wrong and ridiculous.",
        ]:
            res = analyze_text(txt, api_key)
            print(f"Test OK | TOXICITY={res['TOXICITY']:.4f} | text={txt}")
            time.sleep(SLEEP_SECONDS)
        return

    existing = load_existing_ids(SCORES_JSONL)
    errors = load_existing_ids(ERRORS_JSONL)
    queue = build_stratified_queue(args.limit)

    todo = queue[~queue["tweet_id_str"].isin(existing) & ~queue["tweet_id_str"].isin(errors)]
    print(f"Target queue: {len(queue)} | Already scored: {len(queue) - len(todo)} | To score now: {len(todo)}")

    scored_now = 0
    with open(SCORES_JSONL, "a", encoding="utf-8") as f_ok, open(ERRORS_JSONL, "a", encoding="utf-8") as f_err:
        for idx, row in todo.iterrows():
            tid = row["tweet_id_str"]
            text = row["child_text"][:3000]
            for attempt in range(3):
                try:
                    scores = analyze_text(text, api_key)
                    rec = {
                        "tweet_id": tid,
                        "claim_number": int(float(row["claim_number"])) if pd.notna(row["claim_number"]) else None,
                        "depth": int(float(row["depth"])) if pd.notna(row["depth"]) else None,
                        "scores": scores,
                    }
                    f_ok.write(json.dumps(rec) + "\n")
                    f_ok.flush()
                    existing[tid] = rec
                    scored_now += 1
                    if scored_now % 25 == 0:
                        print(f"  Scored {scored_now}/{len(todo)}...", flush=True)
                    time.sleep(SLEEP_SECONDS)
                    break
                except urllib.error.HTTPError as e:
                    body = e.read().decode("utf-8", errors="ignore")
                    if e.code in (401, 403):
                        raise RuntimeError(f"Auth error {e.code}: {body}")
                    if e.code == 400:
                        f_err.write(json.dumps({"tweet_id": tid, "code": 400, "error": body}) + "\n")
                        f_err.flush()
                        time.sleep(SLEEP_SECONDS)
                        break
                    if e.code == 429 or e.code >= 500:
                        wait = 60 if e.code == 429 else 5
                        print(f"  HTTP {e.code}, sleeping {wait}s (attempt {attempt+1}/3)...")
                        time.sleep(wait)
                    else:
                        time.sleep(SLEEP_SECONDS)
                        break
                except Exception as e:
                    print(f"  Error on {tid}: {e}")
                    time.sleep(SLEEP_SECONDS)
                    break

    print(f"Finished scoring. Total cached Perspective scores: {len(existing)}")
    compute_validation(existing)


if __name__ == "__main__":
    main()

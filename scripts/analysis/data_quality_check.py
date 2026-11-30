"""
FibVID Dataset — Data Quality Check
=====================================
Loads all four FibVID CSV files and reports:
  - File-identity / label sanity check
  - Row counts & column names
  - Data types
  - Per-column missing-value counts & percentages
  - Claim-number join integrity across files

Run from the project root:
    .venv\\Scripts\\python scripts\\analysis\\data_quality_check.py
"""

import os
import sys
import textwrap

try:
    import pandas as pd
except ImportError:
    sys.exit("ERROR: pandas is not installed. Activate the project venv or run:\n"
             "  .venv\\Scripts\\pip install pandas")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

EXPECTED_SIGNATURES = {
    "news_claim.csv":        {"claim_num", "group", "text", "source"},
    "origin_tweet.csv":      {"tweet_user", "tweet_id", "group", "similarity"},
    "claim_propagation.csv": {"claim_number", "depth", "parent_id"},
    "user_information.csv":  {"user_id", "follower_count", "following_count"},
}

FILE_PATHS = {
    "news_claim.csv": os.path.join(DATA_DIR, "news_claim", "news_claim.csv"),
    "origin_tweet.csv": os.path.join(DATA_DIR, "claim_propagation", "origin_tweet.csv"),
    "claim_propagation.csv": os.path.join(DATA_DIR, "claim_propagation", "claim_propagation.csv"),
    "user_information.csv": os.path.join(DATA_DIR, "user_information", "user_information.csv"),
}

GROUP_LABELS = {0: "COVID True", 1: "COVID Fake", 2: "Non-COVID True", 3: "Non-COVID Fake"}

SEP = "=" * 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def header(title: str):
    print(f"\n{SEP}\n  {title}\n{SEP}")


def load_csv(filename: str):
    path = FILE_PATHS[filename]
    if not os.path.exists(path):
        print(f"  WARNING: {filename} NOT FOUND at {path}")
        return None
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace", low_memory=False)
    print(f"  Loaded {filename}: {len(df):,} rows x {len(df.columns)} columns")
    return df


def print_missing(df, name: str):
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    summary = pd.DataFrame({
        "dtype":     df.dtypes,
        "non_null":  df.notnull().sum(),
        "missing":   miss,
        "missing_%": miss_pct,
    })
    has_missing = summary[summary["missing"] > 0]
    if has_missing.empty:
        print(f"  [{name}] No missing values in any column.")
    else:
        print(f"  [{name}] Columns with missing values:")
        print(textwrap.indent(has_missing.to_string(), "    "))
    print(f"\n  Full dtype/null table for [{name}]:")
    print(textwrap.indent(summary.to_string(), "    "))


# ---------------------------------------------------------------------------
# 0. File-Identity Sanity Check
# ---------------------------------------------------------------------------
header("0. File-Identity / Label Sanity Check")
print(f"\n  Data directory: {DATA_DIR}")
print(f"  Files present : {os.listdir(DATA_DIR)}\n")

print(f"  {'File':<30}  {'Status':<22}  First-line header (truncated)")
print("  " + "-" * 100)

for fname, expected in EXPECTED_SIGNATURES.items():
    path = FILE_PATHS[fname]
    if not os.path.exists(path):
        print(f"  {fname:<30}  {'MISSING':<22}  -")
        continue
    with open(path, encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
    actual_cols = {c.strip() for c in first_line.split(",")}
    overlap = expected & actual_cols
    if len(overlap) >= 2:
        status = "OK"
    elif len(overlap) == 1:
        status = "PARTIAL MATCH"
    else:
        status = "*** MISLABELED ***"
    print(f"  {fname:<30}  {status:<22}  {first_line[:68]}")

# ---------------------------------------------------------------------------
# 1-4. Load & inspect each file
# ---------------------------------------------------------------------------
header("1. Loading All Four Files")
nc = load_csv("news_claim.csv")
ot = load_csv("origin_tweet.csv")
cp = load_csv("claim_propagation.csv")
ui = load_csv("user_information.csv")

# ---------------------------------------------------------------------------
# news_claim.csv
# ---------------------------------------------------------------------------
header("2. news_claim.csv -- Fact-Checked Claims")
if nc is None:
    print(
        "  news_claim.csv not found.\n"
        "  Download from: https://github.com/merry555/FibVID\n"
        "  Place at: data/news_claim.csv"
    )
else:
    print(f"  Columns: {nc.columns.tolist()}")
    print_missing(nc, "news_claim")
    if "group" in nc.columns:
        print("\n  Group distribution:")
        dist = nc["group"].value_counts().rename(index=GROUP_LABELS)
        print(textwrap.indent(dist.to_string(), "    "))
    if "claim_num" in nc.columns:
        print(f"\n  Unique claim_num: {nc['claim_num'].nunique():,}")
        print(f"  claim_num range : {nc['claim_num'].min()} to {nc['claim_num'].max()}")
    print(f"\n  Sample rows:\n{textwrap.indent(nc.head(3).to_string(), '  ')}")

# ---------------------------------------------------------------------------
# origin_tweet.csv
# ---------------------------------------------------------------------------
header("3. origin_tweet.csv -- Seed Tweets")
if ot is None:
    print("  origin_tweet.csv not found.")
else:
    print(f"  Columns: {ot.columns.tolist()}")
    print_missing(ot, "origin_tweet")
    if "group" in ot.columns:
        print("\n  Group distribution:")
        print(textwrap.indent(ot["group"].value_counts().rename(index=GROUP_LABELS).to_string(), "    "))
    print(f"\n  Sample rows:\n{textwrap.indent(ot.head(3).to_string(), '  ')}")

# ---------------------------------------------------------------------------
# claim_propagation.csv
# ---------------------------------------------------------------------------
header("4. claim_propagation.csv -- Propagation Chain")
if cp is None:
    print("  claim_propagation.csv not found.")
else:
    print(f"  Columns: {cp.columns.tolist()}")
    print_missing(cp, "claim_propagation")
    if "claim_number" in cp.columns:
        print(f"\n  Unique claim_number: {cp['claim_number'].nunique():,}")
        print(f"  claim_number range : {cp['claim_number'].min()} to {cp['claim_number'].max()}")
    if "depth" in cp.columns:
        print(f"\n  Depth stats:\n{textwrap.indent(cp['depth'].describe().to_string(), '    ')}")
    if "group" in cp.columns:
        print("\n  Group distribution:")
        print(textwrap.indent(cp["group"].value_counts().rename(index=GROUP_LABELS).to_string(), "    "))
    print(f"\n  Sample rows:\n{textwrap.indent(cp.head(3).to_string(), '  ')}")

# ---------------------------------------------------------------------------
# user_information.csv
# ---------------------------------------------------------------------------
header("5. user_information.csv -- User Profiles")
if ui is None:
    print("  user_information.csv not found.")
else:
    print(f"  Columns: {ui.columns.tolist()}")
    print_missing(ui, "user_information")
    if "user_id" in ui.columns:
        n_dup = ui["user_id"].duplicated().sum()
        print(f"\n  Unique user_id     : {ui['user_id'].nunique():,}")
        print(f"  Duplicate user_id  : {n_dup:,}")
    print(f"\n  Sample rows:\n{textwrap.indent(ui.head(3).to_string(), '  ')}")

# ---------------------------------------------------------------------------
# Row-count summary
# ---------------------------------------------------------------------------
header("6. Row-Count Summary")
summary_rows = {
    "news_claim.csv":        len(nc) if nc is not None else "NOT FOUND",
    "origin_tweet.csv":      len(ot) if ot is not None else "NOT FOUND",
    "claim_propagation.csv": len(cp) if cp is not None else "NOT FOUND",
    "user_information.csv":  len(ui) if ui is not None else "NOT FOUND",
}
for fname, count in summary_rows.items():
    count_str = f"{count:>10,}" if isinstance(count, int) else f"{count:>10}"
    print(f"  {fname:<30} {count_str} rows")

# ---------------------------------------------------------------------------
# Join integrity -- news_claim vs claim_propagation
# ---------------------------------------------------------------------------
header("7. Join Integrity -- news_claim <-> claim_propagation (via claim_num)")

if nc is not None and cp is not None:
    if "claim_num" in nc.columns and "claim_number" in cp.columns:
        nc_claims = set(nc["claim_num"].dropna().unique())
        cp_claims = set(cp["claim_number"].dropna().unique())
        orphan_cp = cp_claims - nc_claims
        unmatched_nc = nc_claims - cp_claims
        matched = nc_claims & cp_claims
        pct = len(matched) / len(nc_claims) * 100 if nc_claims else 0

        print(f"  Unique claim_num in news_claim           : {len(nc_claims):>6,}")
        print(f"  Unique claim_num in claim_propagation    : {len(cp_claims):>6,}")
        print(f"  Matched (inner join)                     : {len(matched):>6,}")
        print(f"  In propagation but NOT in master (orphan): {len(orphan_cp):>6,}")
        print(f"  In master but NOT in propagation         : {len(unmatched_nc):>6,}")
        print(f"  Coverage (master claims with tweets)     : {pct:.1f}%")
        if orphan_cp:
            print(f"\n  Sample orphan claim_nums (first 10): {sorted(orphan_cp)[:10]}")
        if unmatched_nc:
            print(f"  Claims in master with no propagation rows: {sorted(unmatched_nc)[:10]}")
        if len(orphan_cp) == 0 and len(unmatched_nc) == 0:
            print("\n  => CLEAN JOIN -- claim_num keys match perfectly across both files.")
        elif len(orphan_cp) == 0:
            print(f"\n  => Clean (no orphans); {len(unmatched_nc)} master claims have no propagation rows yet.")
        else:
            print(f"\n  => INTEGRITY ISSUE -- {len(orphan_cp)} orphan claim_nums in propagation file.")
    else:
        missing = []
        if "claim_num" not in nc.columns: missing.append("news_claim.csv")
        if "claim_number" not in cp.columns: missing.append("claim_propagation.csv")
        print(f"  SKIPPED -- claim_num column absent in: {missing}")
        print(f"  news_claim.csv columns       : {nc.columns.tolist()}")
        print(f"  claim_propagation.csv columns: {cp.columns.tolist()}")
else:
    print("  SKIPPED -- one or both files not loaded.")

# ---------------------------------------------------------------------------
# Join integrity -- news_claim vs origin_tweet
# ---------------------------------------------------------------------------
header("8. Join Integrity -- news_claim <-> origin_tweet (via claim_num)")

if nc is not None and ot is not None:
    if "claim_number" in ot.columns and "claim_num" in nc.columns:
        nc_claims = set(nc["claim_num"].dropna().unique())
        ot_claims = set(ot["claim_number"].dropna().unique())
        orphan_ot = ot_claims - nc_claims
        unmatched_ot = nc_claims - ot_claims
        matched_ot = nc_claims & ot_claims
        pct_ot = len(matched_ot) / len(nc_claims) * 100 if nc_claims else 0
        print(f"  Unique claim_num in news_claim   : {len(nc_claims):>6,}")
        print(f"  Unique claim_num in origin_tweet : {len(ot_claims):>6,}")
        print(f"  Matched                           : {len(matched_ot):>6,}")
        print(f"  Orphan in origin_tweet            : {len(orphan_ot):>6,}")
        print(f"  Claims with no origin tweet       : {len(unmatched_ot):>6,}")
        print(f"  Coverage                          : {pct_ot:.1f}%")
    else:
        print(f"  origin_tweet.csv columns: {ot.columns.tolist()}")
        if "claim_number" not in ot.columns:
            print("  NOTE: claim_number not in origin_tweet. May join via tweet_id or group instead.")
else:
    print("  SKIPPED -- one or both files not loaded.")

# ---------------------------------------------------------------------------
# Join integrity -- claim_propagation vs user_information
# ---------------------------------------------------------------------------
header("9. Join Integrity -- claim_propagation <-> user_information (via user_id)")

if cp is not None and ui is not None:
    cp_user_col = next((c for c in ("tweet_user", "user_id") if c in cp.columns), None)
    ui_user_col = next((c for c in ui.columns if "user" in c.lower() and "id" in c.lower()), None)
    print(f"  claim_propagation user column: {cp_user_col}")
    print(f"  user_information user column : {ui_user_col}")
    if cp_user_col and ui_user_col:
        cp_users = set(cp[cp_user_col].dropna().unique())
        ui_users = set(ui[ui_user_col].dropna().unique())
        pct_u = len(cp_users & ui_users) / len(cp_users) * 100 if cp_users else 0
        print(f"  Unique users in propagation        : {len(cp_users):>6,}")
        print(f"  Unique users in user_information   : {len(ui_users):>6,}")
        print(f"  Users with profile info            : {len(cp_users & ui_users):>6,} ({pct_u:.1f}%)")
        print(f"  Propagation users without info     : {len(cp_users - ui_users):>6,}")
    else:
        print("  Could not auto-detect user_id columns. Check column names above.")
else:
    print("  SKIPPED -- one or both files not loaded.")

# ---------------------------------------------------------------------------
# Final summary table
# ---------------------------------------------------------------------------
header("10. Final Summary Table")

records = []
for name, df in [("news_claim.csv", nc), ("origin_tweet.csv", ot),
                 ("claim_propagation.csv", cp), ("user_information.csv", ui)]:
    if df is None:
        records.append({"file": name, "rows": None, "cols": None,
                        "has_claim_num": None, "total_missing_cells": None,
                        "cols_with_missing": None})
        continue
    records.append({
        "file":                name,
        "rows":                len(df),
        "cols":                len(df.columns),
        "has_claim_num":       ("claim_num" in df.columns or "claim_number" in df.columns),
        "total_missing_cells": int(df.isnull().sum().sum()),
        "cols_with_missing":   int((df.isnull().sum() > 0).sum()),
    })

final_df = pd.DataFrame(records).set_index("file")
print(textwrap.indent(final_df.to_string(), "  "))
print(f"\n{'='*70}")
print("  Data quality check complete.")
print(f"{'='*70}\n")

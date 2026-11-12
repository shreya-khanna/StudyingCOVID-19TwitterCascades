"""
pilot_subset.py
---------------
Sample 40 parent-child pairs per depth for depths 1-5 from
data/offline_intensity_sample.csv (seed 42), spread across claims
(cap 3 pairs per claim per depth where possible).

Writes:
  data/pilot_ids.json   - {"ids": [...], "pairs": [...]}
    ids  : sorted list of unique text ids needed (tweet_id and parent_id,
           no prefix, shared id space)
    pairs: list of sampled rows with metadata, for use by pilot_analysis.py
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SEED       = 42
PAIRS_PER_DEPTH = 40
CAP_PER_CLAIM   = 3
DEPTHS          = [1, 2, 3, 4, 5]

DATA_DIR  = Path(__file__).resolve().parent / "data"
INPUT_CSV = DATA_DIR / "offline_intensity_sample.csv"
OUT_JSON  = DATA_DIR / "pilot_ids.json"


def sample_pairs(rows: list, depth: int, rng: random.Random) -> list:
    """
    Return up to PAIRS_PER_DEPTH rows for the given depth, spread across
    claims (cap CAP_PER_CLAIM per claim where possible).
    """
    depth_rows = [r for r in rows if int(r["depth"]) == depth]

    # Group by claim
    by_claim: dict[str, list] = defaultdict(list)
    for r in depth_rows:
        by_claim[r["claim_number"]].append(r)

    # Shuffle within each claim
    for lst in by_claim.values():
        rng.shuffle(lst)

    # Round-robin: take up to CAP_PER_CLAIM from each claim in shuffled claim order
    claims = list(by_claim.keys())
    rng.shuffle(claims)

    selected = []
    # First pass: up to CAP_PER_CLAIM per claim
    slots_used: dict[str, int] = defaultdict(int)
    for _ in range(CAP_PER_CLAIM):
        for claim in claims:
            if len(selected) >= PAIRS_PER_DEPTH:
                break
            pool = by_claim[claim]
            if slots_used[claim] < len(pool):
                selected.append(pool[slots_used[claim]])
                slots_used[claim] += 1
        if len(selected) >= PAIRS_PER_DEPTH:
            break

    # Second pass: fill remainder from any claim (cap exhausted)
    if len(selected) < PAIRS_PER_DEPTH:
        remaining = [
            r for claim in claims
            for r in by_claim[claim][slots_used[claim]:]
        ]
        rng.shuffle(remaining)
        selected.extend(remaining[: PAIRS_PER_DEPTH - len(selected)])

    return selected[:PAIRS_PER_DEPTH]


def main() -> None:
    with open(INPUT_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    rng = random.Random(SEED)

    all_pairs = []
    print(f"Sampling {PAIRS_PER_DEPTH} pairs per depth (cap {CAP_PER_CLAIM}/claim, seed {SEED})")
    print()

    for depth in DEPTHS:
        sampled = sample_pairs(rows, depth, rng)
        actual_claims = len({r["claim_number"] for r in sampled})
        print(f"  depth {depth}: {len(sampled):>2} pairs from {actual_claims} claims")
        all_pairs.extend(sampled)

    print(f"\nTotal sampled pairs : {len(all_pairs)}")

    # Collect unique text ids (shared id space: tweet_id and parent_id)
    text_ids: set[str] = set()
    for r in all_pairs:
        pt = (r.get("parent_text") or "").strip()
        ct = (r.get("child_text")  or "").strip()
        if pt:
            text_ids.add(r["parent_id"])
        if ct:
            text_ids.add(r["tweet_id"])

    # Pair metadata for pilot_analysis.py (keep only what's needed)
    keep_fields = [
        "claim_number", "group", "claim_type", "depth",
        "tweet_id", "parent_id", "parent_text", "child_text",
        "child_toxicity", "parent_toxicity", "signed_toxicity_delta",
    ]
    pair_records = [
        {k: r[k] for k in keep_fields if k in r}
        for r in all_pairs
    ]

    out = {
        "ids":   sorted(text_ids),
        "pairs": pair_records,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    print(f"Unique text ids needed : {len(text_ids)}")
    print(f"Written -> {OUT_JSON}")


if __name__ == "__main__":
    main()

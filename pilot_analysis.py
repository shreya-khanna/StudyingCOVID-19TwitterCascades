"""
pilot_analysis.py
-----------------
Analyse the Perspective API pilot scores against existing Toxic-BERT
toxicity scores in data/offline_intensity_sample.csv.

Reads:
  data/perspective_scores.jsonl   - Perspective scores per text id
  data/pilot_ids.json             - sampled pairs + metadata
  data/offline_intensity_sample.csv (fallback for any missing metadata)

Produces (figures/pilot/pilot_*.png):
  pilot_scatter.png   - TOXICITY (Perspective) vs child_toxicity (Toxic-BERT),
                        Spearman rho and n annotated
  pilot_by_depth.png  - mean child TOXICITY by depth, both tools, with n
  pilot_signed.png    - mean signed change (child minus parent) by depth,
                        both tools
  pilot_top10.png     - table of 10 highest-Perspective-TOXICITY texts
"""

import json
import csv
import sys
from pathlib import Path
from collections import defaultdict

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "figures"
PILOT_DIR = FIG_DIR / "pilot"
FIG_DIR.mkdir(exist_ok=True)
PILOT_DIR.mkdir(exist_ok=True)

SCORES_JSONL = DATA_DIR / "perspective_scores.jsonl"
PILOT_JSON   = DATA_DIR / "pilot_ids.json"
INPUT_CSV    = DATA_DIR / "offline_intensity_sample.csv"

# -------------------------------------------------------------------
# Load Perspective scores
# -------------------------------------------------------------------

def load_perspective_scores(path: Path) -> dict:
    """Return {id: {attr: score, ...}} for all scored ids."""
    scores = {}
    if not path.exists():
        return scores
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj and "scores" in obj:
                    scores[obj["id"]] = obj["scores"]
            except json.JSONDecodeError:
                pass
    return scores


# -------------------------------------------------------------------
# Load pilot pairs
# -------------------------------------------------------------------

def load_pilot_pairs(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["pairs"]


# -------------------------------------------------------------------
# Build analysis dataframe (pure dicts, no pandas dependency)
# -------------------------------------------------------------------

def build_records(pairs: list, persp: dict) -> list:
    """
    For each sampled pair, attach Perspective TOXICITY for both child and parent.
    Returns list of dicts with fields:
      depth, claim_number, claim_type,
      tweet_id, parent_id,
      child_text, parent_text,
      bert_child, bert_parent,        <- Toxic-BERT from CSV
      persp_child, persp_parent,      <- Perspective TOXICITY
      persp_signed, bert_signed       <- child - parent
    """
    records = []
    missing_child  = 0
    missing_parent = 0

    for p in pairs:
        cid = p.get("tweet_id",  "")
        pid = p.get("parent_id", "")

        pc = persp.get(cid)
        pp = persp.get(pid)

        if pc is None:
            missing_child += 1
            continue
        if pp is None:
            missing_parent += 1
            continue

        try:
            bert_c = float(p["child_toxicity"])
            bert_p = float(p["parent_toxicity"])
        except (KeyError, ValueError, TypeError):
            continue

        persp_c = pc.get("TOXICITY")
        persp_p = pp.get("TOXICITY")
        if persp_c is None or persp_p is None:
            continue

        records.append({
            "depth":       int(p["depth"]),
            "claim":       p.get("claim_number", ""),
            "claim_type":  p.get("claim_type", ""),
            "tweet_id":    cid,
            "parent_id":   pid,
            "child_text":  p.get("child_text", ""),
            "bert_child":  bert_c,
            "bert_parent": bert_p,
            "persp_child": persp_c,
            "persp_parent":persp_p,
            "persp_signed":persp_c - persp_p,
            "bert_signed": bert_c  - bert_p,
        })

    if missing_child or missing_parent:
        print(f"  [warn] Pairs skipped: {missing_child} missing child score, "
              f"{missing_parent} missing parent score")

    return records


# -------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------

def plot_scatter(records: list) -> None:
    """a) Scatter: Perspective TOXICITY vs Toxic-BERT toxicity, Spearman rho."""
    import matplotlib.pyplot as plt
    from scipy import stats

    x = [r["bert_child"]  for r in records]
    y = [r["persp_child"] for r in records]
    n = len(x)

    rho, pval = stats.spearmanr(x, y)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x, y, alpha=0.55, s=40, color="#5B8DB8", edgecolors="white",
               linewidths=0.4)

    # Regression line
    slope, intercept, *_ = stats.linregress(x, y)
    xs = [min(x), max(x)]
    ax.plot(xs, [slope * v + intercept for v in xs],
            color="#E05C5C", linewidth=1.5, linestyle="--", label="OLS")

    ax.set_xlabel("Toxic-BERT toxicity (child)", fontsize=12)
    ax.set_ylabel("Perspective TOXICITY (child)", fontsize=12)
    ax.set_title("Perspective vs Toxic-BERT: child toxicity", fontsize=13, fontweight="bold")
    ax.text(0.05, 0.93,
            f"Spearman $\\rho$ = {rho:.3f}\nn = {n}",
            transform=ax.transAxes, fontsize=11,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    ax.legend(fontsize=10)
    plt.tight_layout()
    out = PILOT_DIR / "pilot_scatter.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_by_depth(records: list) -> None:
    """b) Mean child TOXICITY by depth, both tools, with n."""
    import matplotlib.pyplot as plt
    import numpy as np

    depths = sorted({r["depth"] for r in records})
    bert_means, persp_means, ns = [], [], []
    for d in depths:
        sub = [r for r in records if r["depth"] == d]
        ns.append(len(sub))
        bert_means.append(sum(r["bert_child"]  for r in sub) / len(sub))
        persp_means.append(sum(r["persp_child"] for r in sub) / len(sub))

    x = np.arange(len(depths))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w/2, bert_means,  w, label="Toxic-BERT",  color="#5B8DB8", alpha=0.85)
    b2 = ax.bar(x + w/2, persp_means, w, label="Perspective", color="#E0904A", alpha=0.85)

    # Annotate n
    for xi, n in zip(x, ns):
        ax.text(xi, max(bert_means[depths.index(depths[x.tolist().index(xi)])],
                        persp_means[depths.index(depths[x.tolist().index(xi)])]) + 0.005,
                f"n={n}", ha="center", fontsize=9, color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Depth {d}" for d in depths])
    ax.set_ylabel("Mean child toxicity", fontsize=12)
    ax.set_title("Mean child toxicity by depth", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(max(bert_means), max(persp_means)) * 1.25)
    plt.tight_layout()
    out = PILOT_DIR / "pilot_by_depth.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_signed(records: list) -> None:
    """c) Mean signed change (child minus parent) by depth, both tools."""
    import matplotlib.pyplot as plt
    import numpy as np

    depths = sorted({r["depth"] for r in records})
    bert_means, persp_means = [], []
    for d in depths:
        sub = [r for r in records if r["depth"] == d]
        bert_means.append(sum(r["bert_signed"]  for r in sub) / len(sub))
        persp_means.append(sum(r["persp_signed"] for r in sub) / len(sub))

    x = np.arange(len(depths))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, bert_means,  w, label="Toxic-BERT",  color="#5B8DB8", alpha=0.85)
    ax.bar(x + w/2, persp_means, w, label="Perspective", color="#E0904A", alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Depth {d}" for d in depths])
    ax.set_ylabel("Mean signed change (child \u2212 parent)", fontsize=12)
    ax.set_title("Mean signed toxicity change by depth", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    out = PILOT_DIR / "pilot_signed.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def redact_profanity(text: str) -> str:
    """Replace curse words and profanity variations with [redacted]."""
    import re
    profanity_pattern = re.compile(
        r'(?i)\b(fuck\w*|bullshit\w*|shit\w*|asshole\w*|dumbass\w*|jackass\w*|bitch\w*|bastard\w*|cunt\w*|dick\w*|damn\w*|piss\w*|ass)\b|#\w*fuck\w*',
        re.IGNORECASE,
    )
    return profanity_pattern.sub("[redacted]", text)


def plot_top10(records: list) -> None:
    """d) Table of 10 highest-Perspective-TOXICITY texts with full text and redacted profanity."""
    import matplotlib.pyplot as plt
    import textwrap
    import html

    top10 = sorted(records, key=lambda r: r["persp_child"], reverse=True)[:10]

    col_labels  = ["Depth", "Claim", "Claim type",
                   "Perspective\nTOXICITY", "Toxic-BERT\ntoxicity",
                   "Child text (Full text, [redacted])"]
    col_widths  = [0.06, 0.07, 0.12, 0.12, 0.12, 0.51]

    cell_data   = []
    row_colours = []
    line_counts = []

    palette = ["#FFFFFF", "#F6FAFD"]
    for i, r in enumerate(top10):
        # Decode HTML entities and clean extra whitespace / carriage returns
        cleaned_text = html.unescape(r["child_text"])
        cleaned_text = cleaned_text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
        cleaned_text = " ".join(cleaned_text.split())

        # Redact curse words
        redacted_text = redact_profanity(cleaned_text)

        # Wrap full text cleanly for display
        wrapped_text = textwrap.fill(redacted_text, width=60)
        num_lines = wrapped_text.count("\n") + 1
        line_counts.append(num_lines)

        cell_data.append([
            str(r["depth"]),
            str(r["claim"]),
            str(r["claim_type"])[:20],
            f"{r['persp_child']:.4f}",
            f"{r['bert_child']:.4f}",
            wrapped_text,
        ])
        row_colours.append([palette[i % 2]] * len(col_labels))

    # Calculate required figure height dynamically based on total lines of text
    total_lines = sum(line_counts)
    fig_height = max(10.0, 3.0 + total_lines * 0.28)
    fig, ax = plt.subplots(figsize=(17, fig_height))
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc="left",
        loc="center",
        cellColours=row_colours,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    # Style header
    header_height = 0.045
    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_height(header_height)
        cell.set_facecolor("#2C5F8A")
        cell.set_text_props(color="white", fontweight="bold", verticalalignment="center")
        if j < 5:
            cell.set_text_props(horizontalalignment="center")

    # Style each row with sufficient vertical height for multi-line full text
    for i in range(len(top10)):
        row_idx = i + 1
        # Proportional cell height to guarantee text stays comfortably inside cell box
        row_height = max(0.055, 0.025 * line_counts[i] + 0.015)
        for j in range(len(col_labels)):
            cell = tbl[row_idx, j]
            cell.set_height(row_height)
            cell.set_edgecolor("#D0D7DE")
            cell.set_text_props(verticalalignment="center")
            if j < 5:
                cell.set_text_props(horizontalalignment="center")

    ax.set_title("Top 10 Texts by Perspective TOXICITY (Pilot Sample)",
                 fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    out = PILOT_DIR / "pilot_top10.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:
    import matplotlib
    matplotlib.use("Agg")   # headless

    print("Loading data ...")

    if not SCORES_JSONL.exists():
        sys.exit(f"[ERROR] {SCORES_JSONL} not found. Run score_perspective.py first.")
    if not PILOT_JSON.exists():
        sys.exit(f"[ERROR] {PILOT_JSON} not found. Run pilot_subset.py first.")

    persp = load_perspective_scores(SCORES_JSONL)
    pairs = load_pilot_pairs(PILOT_JSON)
    print(f"  Perspective scores loaded : {len(persp):,}")
    print(f"  Pilot pairs loaded        : {len(pairs):,}")

    records = build_records(pairs, persp)
    print(f"  Pairs with both scores    : {len(records):,}")

    if not records:
        sys.exit("[ERROR] No records with both Perspective and Toxic-BERT scores. "
                 "Check that pilot scoring has been run.")

    depths = sorted({r["depth"] for r in records})
    print(f"  Depths present            : {depths}")
    print()

    print("Producing figures ...")
    plot_scatter(records)
    plot_by_depth(records)
    plot_signed(records)
    plot_top10(records)

    print()
    print("Summary statistics")
    print("-" * 42)
    from scipy import stats
    x = [r["bert_child"]  for r in records]
    y = [r["persp_child"] for r in records]
    rho, _ = stats.spearmanr(x, y)
    print(f"  Spearman rho (child tox)  : {rho:.4f}  (n={len(x)})")
    for d in depths:
        sub = [r for r in records if r["depth"] == d]
        pm  = sum(r["persp_child"]  for r in sub) / len(sub)
        bm  = sum(r["bert_child"]   for r in sub) / len(sub)
        ps  = sum(r["persp_signed"] for r in sub) / len(sub)
        bs  = sum(r["bert_signed"]  for r in sub) / len(sub)
        print(f"  depth {d} (n={len(sub):2d}): "
              f"mean persp={pm:.4f}  bert={bm:.4f}  "
              f"persp_delta={ps:+.4f}  bert_delta={bs:+.4f}")

    print()
    print(f"Figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()

"""
extract_chain_paths.py
-----------------------
Task 3: Find 3 chain-like cascades (max_depth >= 4, low branching along path)
and export, for each, one root-to-leaf path of 4 consecutive posts (depth 0→4).

For every path node prints:
  - depth
  - post_text (first 300 chars)
  - semantic_change vs parent  (cosine-distance from sentence-BERT)
  - toxicity (ToxicBERT score)

The 3 selected cascades are:
  ① Claim 275  – 110 posts, max_depth=4, path out-degrees [101, 1, 1, 1, 0]
                 → most chain-like linear sub-thread
  ② Claim 269  – 168 posts (largest CC=109), max_depth=4, path [99, 1, 1, 1, 0]
  ③ Claim 90   – 22 posts,  max_depth=4, path [17, 1, 1, 2, 0]

These three were chosen because the chain segment (depths 1→2→3→4) has
out-degree 1 at every internal node, i.e. a strict linear chain beyond the
initial broadcast hub.

Outputs to stdout (so you can review and pick).
"""

from pathlib import Path
import sys
sys.stdout.reconfigure(encoding='utf-8')
import textwrap
import numpy as np
import pandas as pd
import torch
import networkx as nx
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT     = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# -- load data ----------------------------------------------------------------─
prop = pd.read_csv(DATA_DIR / "claim_propagation" / "claim_propagation.csv",
                   low_memory=False)
covid = prop[prop["group"].isin([0, 1])].copy()
covid["depth"]     = pd.to_numeric(covid["depth"],     errors="coerce").fillna(0).astype(int)
covid["tweet_id"]  = pd.to_numeric(covid["tweet_id"],  errors="coerce")
covid["parent_id"] = pd.to_numeric(covid["parent_id"], errors="coerce")

# -- load models --------------------------------------------------------------─
print("Loading Sentence-BERT…", flush=True)
sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Loading ToxicBERT…", flush=True)
tok    = AutoTokenizer.from_pretrained("unitary/toxic-bert")
tmodel = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
tmodel.eval()

CATEGORIES = ["toxicity", "severe_toxic", "profanity", "violence", "harassment", "hate"]


def score_texts(texts: list[str]):
    """Return (embeddings_array, toxicity_array)."""
    embs   = sbert.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    inputs = tok(texts, return_tensors="pt", padding=True,
                 truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.sigmoid(tmodel(**inputs).logits).numpy()
    tox = probs[:, 0]   # index 0 = toxicity
    return embs, tox


def build_graph(claim_id: int):
    cdf    = covid[covid["claim_number"] == claim_id]
    G      = nx.DiGraph()
    d_map  = {}
    t_map  = {}
    for _, r in cdf.iterrows():
        tid = int(r["tweet_id"])
        pid = int(r["parent_id"]) if pd.notna(r["parent_id"]) else 0
        d   = int(r["depth"])
        txt = str(r["post_text"]) if pd.notna(r["post_text"]) else ""
        d_map[tid]  = d
        t_map[tid]  = txt
        G.add_node(tid, depth=d)
        if pid != 0 and pid != tid:
            G.add_edge(pid, tid)

    # use largest connected component
    UG  = G.to_undirected()
    lcc = max(nx.connected_components(UG), key=len)
    subG = G.subgraph(lcc).copy()
    return subG, d_map, t_map


def find_best_chain_path(G, d_map, target_depth: int = 4):
    """
    DFS to find all root-to-depth-4 paths of exactly 5 nodes.
    Rank by 'chain-likeness': prefer paths where every intermediate node
    has out-degree == 1 (strict linear chain beyond the root).
    Returns the single best path (list of node IDs).
    """
    roots = [n for n in G.nodes() if G.in_degree(n) == 0]
    best_path  = None
    best_score = float("inf")   # lower = more chain-like

    for root in roots:
        stack = [[root]]
        while stack:
            path = stack.pop()
            curr = path[-1]
            children = list(G.successors(curr))

            if not children:
                if len(path) == (target_depth + 1) and d_map[path[-1]] >= target_depth:
                    # Score: sum of out-degrees of all non-leaf path nodes
                    score = sum(G.out_degree(n) for n in path[:-1])
                    if score < best_score:
                        best_score = score
                        best_path  = path
            else:
                for c in children:
                    if c not in path and len(path) <= target_depth:
                        stack.append(path + [c])

    return best_path, best_score


# -- candidate claims ----------------------------------------------------------
CANDIDATES = [
    {"claim": 275, "label": "Claim 275 – COVID Fake (110 posts, max_d=4)"},
    {"claim": 269, "label": "Claim 269 – COVID Fake (168 posts, max_d=4)"},
    {"claim": 90,  "label": "Claim 90  – COVID Fake (23 posts,  max_d=4)"},
]

SEP = "=" * 80

for i, cand in enumerate(CANDIDATES, 1):
    cid   = cand["claim"]
    label = cand["label"]

    G, d_map, t_map = build_graph(cid)
    path, score     = find_best_chain_path(G, d_map, target_depth=4)

    if path is None:
        print(f"\n{SEP}")
        print(f"Chain Candidate {i}: {label}")
        print("  (WARNING)  No path reaching depth 4 found.")
        continue

    # Score the path
    texts  = [t_map[n] for n in path]
    embs, tox = score_texts(texts)

    print(f"\n{SEP}")
    print(f"Chain Candidate {i}: {label}")
    print(f"  Path chain-score (sum out-deg of non-leaf nodes): {score}")
    print(f"  Out-degrees along path: {[G.out_degree(n) for n in path]}")
    print()

    for j, (node, txt, toxicity) in enumerate(zip(path, texts, tox)):
        depth = d_map[node]
        if j == 0:
            sem_str = "N/A (root)"
        else:
            sim    = float(np.dot(embs[j - 1], embs[j]))
            change = max(0.0, min(1.0, 1.0 - sim))
            sem_str = f"{change:.4f}"

        print(f"  -- Node {j}  |  Depth {depth}  |  Tweet ID: {node}")
        print(f"     Toxicity (ToxicBERT): {toxicity:.4f}")
        print(f"     Semantic change vs parent: {sem_str}")
        # Wrap text neatly
        wrapped = textwrap.fill(txt, width=90, initial_indent="     ",
                                subsequent_indent="     ")
        print(f"     Post text:\n{wrapped}")
        print()

print(f"\n{SEP}")
print("Done. Review the three paths above and pick one for your report.")

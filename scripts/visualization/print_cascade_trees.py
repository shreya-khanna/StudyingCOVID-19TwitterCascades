"""
print_cascade_trees.py
Print the full tree structure of claims 12, 90, and 262
showing tweet text at every node.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import networkx as nx
from pathlib import Path

ROOT     = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

prop = pd.read_csv(DATA_DIR / "claim_propagation" / "claim_propagation.csv",
                   low_memory=False)
covid = prop[prop["group"].isin([0, 1])].copy()
covid["depth"]     = pd.to_numeric(covid["depth"],     errors="coerce").fillna(0).astype(int)
covid["tweet_id"]  = pd.to_numeric(covid["tweet_id"],  errors="coerce")
covid["parent_id"] = pd.to_numeric(covid["parent_id"], errors="coerce")
covid["claim_type"]= covid["group"].map({0: "COVID True", 1: "COVID Fake"})


def build_graph(cid):
    cdf = covid[covid["claim_number"] == cid].copy()
    G = nx.DiGraph()
    d_map, t_map = {}, {}
    for _, r in cdf.iterrows():
        tid = int(r["tweet_id"])
        pid = int(r["parent_id"]) if pd.notna(r["parent_id"]) else 0
        d_map[tid] = int(r["depth"])
        t_map[tid] = str(r["post_text"]).replace("\r", "").replace("\n", " ") \
                     if pd.notna(r["post_text"]) else ""
        G.add_node(tid)
        if pid != 0 and pid != tid:
            G.add_edge(pid, tid)
    lcc  = max(nx.connected_components(G.to_undirected()), key=len)
    subG = G.subgraph(lcc).copy()
    roots = [n for n in subG.nodes() if subG.in_degree(n) == 0]
    return subG, d_map, t_map, roots[0], cdf


def print_tree(subG, d_map, t_map, node, prefix="", is_last=True,
               max_children_shown=8, max_text_len=110):
    connector = "`-- " if is_last else "|-- "
    d         = d_map[node]
    txt       = t_map[node][:max_text_len]
    n_ch      = subG.out_degree(node)
    print(f"{prefix}{connector}[depth={d}, children={n_ch}]  {txt}")

    children     = list(subG.successors(node))
    child_prefix = prefix + ("    " if is_last else "|   ")

    shown = children[:max_children_shown]
    omit  = len(children) - len(shown)

    for i, c in enumerate(shown):
        print_tree(subG, d_map, t_map, c,
                   child_prefix,
                   is_last=(i == len(shown) - 1 and omit == 0),
                   max_children_shown=max_children_shown,
                   max_text_len=max_text_len)

    if omit > 0:
        print(f"{child_prefix}`-- ... ({omit} more replies not shown)")


DEPTH_LABEL_COLORS = {0: "ROOT", 1: "d1", 2: "d2", 3: "d3", 4: "d4"}

for cid in [12, 90, 262]:
    subG, d_map, t_map, root, cdf = build_graph(cid)
    ct    = cdf["claim_type"].iloc[0]
    size  = len(cdf)
    max_d = int(cdf["depth"].max())

    depth_dist = cdf["depth"].value_counts().sort_index().to_dict()
    dist_str   = "  ".join(f"d{k}:{v}" for k, v in depth_dist.items())

    print()
    print("=" * 78)
    print(f"  CLAIM {cid}  |  {ct}  |  size={size}  |  max_depth={max_d}")
    print(f"  Depth distribution: {dist_str}")
    print("=" * 78)
    print()
    print_tree(subG, d_map, t_map, root,
               max_children_shown=10,   # show up to 10 branches per node
               max_text_len=110)
    print()

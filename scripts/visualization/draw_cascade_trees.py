"""
draw_cascade_trees.py
---------------------
Draws three real cascade trees using NetworkX with a hierarchical layout:

  1. Star-like  – Claim 12  (size=49, max_depth=1, star_ratio≈1.0)
  2. Chain-like – Claim 90  (size=22, max_depth=4, chain path out-degrees [1,1,2,0])
  3. Branching  – Claim 262 (size=224, max_depth=4, star_ratio≈0.03,
                             most nodes at depths 2–3)

Nodes are coloured by depth (0=root → 4=deepest).
Edges flow parent→child.
Each panel is labelled with claim number, size, and max depth.

Output: figures/cascade_structure/cascade_trees_three_types.png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import pandas as pd
import numpy as np

ROOT     = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "figures"
CASCADE_DIR = FIG_DIR / "cascade_structure"
FIG_DIR.mkdir(exist_ok=True)
CASCADE_DIR.mkdir(exist_ok=True)

# ── colour palette by depth ──────────────────────────────────────────────────
DEPTH_COLORS = {
    0: "#0F172A",  # Slate-900  – root / origin
    1: "#2563EB",  # Blue-600
    2: "#059669",  # Emerald-600
    3: "#D97706",  # Amber-600
    4: "#DC2626",  # Red-600
    5: "#7C3AED",  # Violet-600
    6: "#DB2777",  # Pink-600
}
DEPTH_NAMES = {
    0: "Depth 0 (Origin)",
    1: "Depth 1",
    2: "Depth 2",
    3: "Depth 3",
    4: "Depth 4",
    5: "Depth 5",
    6: "Depth 6",
}
EDGE_COLOR  = "#94A3B8"   # Slate-400

# ── load data ────────────────────────────────────────────────────────────────
prop = pd.read_csv(DATA_DIR / "claim_propagation" / "claim_propagation.csv",
                   low_memory=False)
covid = prop[prop["group"].isin([0, 1])].copy()
covid["depth"]      = pd.to_numeric(covid["depth"],      errors="coerce").fillna(0).astype(int)
covid["tweet_id"]   = pd.to_numeric(covid["tweet_id"],   errors="coerce")
covid["parent_id"]  = pd.to_numeric(covid["parent_id"],  errors="coerce")
covid["claim_type"] = covid["group"].map({0: "COVID True", 1: "COVID Fake"})


# ── helpers ───────────────────────────────────────────────────────────────────
def build_cascade(claim_id: int):
    """Return (DiGraph, depth_map, size, max_depth, root, claim_type)."""
    cdf   = covid[covid["claim_number"] == claim_id]
    G     = nx.DiGraph()
    d_map = {}
    for _, r in cdf.iterrows():
        tid = int(r["tweet_id"])
        pid = int(r["parent_id"]) if pd.notna(r["parent_id"]) else 0
        d   = int(r["depth"])
        d_map[tid] = d
        G.add_node(tid, depth=d)
        if pid != 0 and pid != tid:
            G.add_edge(pid, tid)

    # keep largest connected component
    UG         = G.to_undirected()
    largest_cc = max(nx.connected_components(UG), key=len)
    subG       = G.subgraph(largest_cc).copy()

    roots = [n for n in subG.nodes() if subG.in_degree(n) == 0]
    root  = roots[0]   # pick first/only root

    ct    = cdf["claim_type"].iloc[0]
    return subG, d_map, len(cdf), int(cdf["depth"].max()), root, ct


def leaf_weighted_pos(G, root, depth_map, width: float = 1.0):
    """
    Compute (x, y) positions using a leaf-weighted recursive layout.
    Horizontally, each node gets space proportional to its subtree leaf count.
    Vertically,  y = -depth so root is at top.
    """
    # count leaves in every subtree
    leaf_count: dict = {}

    def _count(node):
        children = list(G.successors(node))
        if not children:
            leaf_count[node] = 1
            return 1
        total = sum(_count(c) for c in children)
        leaf_count[node] = total
        return total

    _count(root)
    total = leaf_count[root]

    pos = {root: (0.5, 0.0)}

    def _layout(node, left, right):
        children = list(G.successors(node))
        if not children:
            return
        curr = left
        for c in children:
            share = leaf_count[c] / leaf_count[node]
            c_w   = (right - left) * share
            pos[c] = (curr + c_w / 2.0, -float(depth_map.get(c, 0)))
            _layout(c, curr, curr + c_w)
            curr += c_w

    _layout(root, 0.0, 1.0)
    return pos


def node_color_list(G, d_map):
    return [DEPTH_COLORS.get(d_map.get(n, 0), "#64748B") for n in G.nodes()]


def draw_panel(ax, G, d_map, pos, claim_id, size, max_d, label, ct,
               node_size_base=60, alpha=0.90):
    """Render a single cascade tree panel."""
    ax.set_facecolor("#F8FAFC")

    colors  = node_color_list(G, d_map)
    n_nodes = G.number_of_nodes()

    # Scale node size so dense cascades don't overlap too much
    ns = max(10, min(node_size_base, 2_000 // max(n_nodes, 1)))

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color=EDGE_COLOR,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=8,
        width=0.7,
        alpha=0.55,
        connectionstyle="arc3,rad=0.05",
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=colors,
        node_size=ns,
        linewidths=0.5,
        edgecolors="white",
        alpha=alpha,
    )

    # Label title
    ct_tag = "COVID Fake" if ct == "COVID Fake" else "COVID True"
    ax.set_title(
        f"{label}\nClaim #{claim_id}  ·  {ct_tag}\nSize = {size}  ·  Max depth = {max_d}",
        fontsize=11, fontweight="bold", pad=10,
        color="#1E293B",
    )
    ax.axis("off")

    # Depth-distribution bar annotation (top-right)
    depth_series = pd.Series(d_map).value_counts().sort_index()
    bar_text = "  ".join(
        f"d{d}:{cnt}" for d, cnt in depth_series.items()
    )
    ax.text(
        0.98, 0.01, bar_text,
        transform=ax.transAxes,
        fontsize=7, ha="right", va="bottom",
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F1F5F9",
                  edgecolor="#CBD5E1", alpha=0.9),
    )


# ── build the three cascades ─────────────────────────────────────────────────
# Star-like:  claim 12  (star_ratio=1.0, max_depth=1, all 48 replies at d=1)
G_star, d_star, sz_star, md_star, root_star, ct_star = build_cascade(12)

# Chain-like: claim 90  (small cascade, max_depth=4, path with out_deg=[1,1,2,0])
G_chain, d_chain, sz_chain, md_chain, root_chain, ct_chain = build_cascade(90)

# Branching:  claim 262 (max_depth=4, star_ratio≈0.03, mass at depths 2–3)
G_branch, d_branch, sz_branch, md_branch, root_branch, ct_branch = build_cascade(262)

pos_star  = leaf_weighted_pos(G_star,  root_star,  d_star)
pos_chain = leaf_weighted_pos(G_chain, root_chain, d_chain)
pos_branch = leaf_weighted_pos(G_branch, root_branch, d_branch)

# ── figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 9))
fig.patch.set_facecolor("#FFFFFF")

panel_specs = [
    (axes[0], G_star,   d_star,   pos_star,   12,  sz_star,  md_star,  "① Star-Like",   ct_star,  90),
    (axes[1], G_chain,  d_chain,  pos_chain,  90,  sz_chain, md_chain, "② Narrow Multi-Hop",  ct_chain, 140),
    (axes[2], G_branch, d_branch, pos_branch, 262, sz_branch,md_branch,"③ Branching",   ct_branch,18),
]

for ax, G, d_map, pos, cid, size, max_d, lbl, ct, ns_base in panel_specs:
    draw_panel(ax, G, d_map, pos, cid, size, max_d, lbl, ct, node_size_base=ns_base)

# ── shared depth legend ───────────────────────────────────────────────────────
max_depth_shown = 4
legend_handles = [
    mpatches.Patch(
        facecolor=DEPTH_COLORS[d],
        edgecolor="white",
        label=DEPTH_NAMES[d],
        linewidth=1.2,
    )
    for d in range(max_depth_shown + 1)
]
fig.legend(
    handles=legend_handles,
    title="Node Colour = Cascade Depth",
    title_fontsize=10,
    loc="lower center",
    ncol=max_depth_shown + 1,
    frameon=True,
    facecolor="white",
    edgecolor="#CBD5E1",
    fontsize=9,
    bbox_to_anchor=(0.5, -0.04),
)

fig.suptitle(
    "Three Real COVID Cascade Topologies  ·  Nodes coloured by Depth  ·  Edges: parent → child",
    fontsize=14, fontweight="bold", y=1.01, color="#0F172A",
)
fig.tight_layout()
out = CASCADE_DIR / "cascade_trees_three_types.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

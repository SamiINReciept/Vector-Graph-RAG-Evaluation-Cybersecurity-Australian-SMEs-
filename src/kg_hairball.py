from __future__ import annotations

import json
import pickle
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

from .kg_viz import TYPE_COLORS, REGION_COLORS, region_of, component_layout


def _load(nodes_path, edges_path):
    with open(nodes_path, "rb") as f:
        nodes = pickle.load(f)
    with open(edges_path, "rb") as f:
        edges = pickle.load(f)
    return nodes, edges


def _build_graph(nodes, edges):
    """One nx.Graph with the entity type on each node and, on each edge, the
    relation and the region of the document it came from (parallel triples
    between the same pair collapse — the first one's provenance wins)."""
    G = nx.Graph()
    for node_id, node in nodes.items():
        G.add_node(node_id, label=node.name, type=node.type)
    for edge in edges:
        if G.has_edge(edge.source_id, edge.target_id):
            continue
        G.add_edge(
            edge.source_id,
            edge.target_id,
            relation=edge.relation,
            region=region_of(edge.source_doc),
            source_doc=edge.source_doc,
        )
    return G


def _draw_graph(G, pos, ax, node_size, label_nodes, label_size, edge_width=0.7, edge_alpha=0.5):
    """Shared drawing: nodes coloured by entity type, edges coloured by the
    region of their source document, labels only for the nodes asked for."""
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color=[REGION_COLORS[d["region"]] for _, _, d in G.edges(data=True)],
        alpha=edge_alpha,
        width=edge_width,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=node_size,
        node_color=[TYPE_COLORS.get(d["type"], TYPE_COLORS["Other"]) for _, d in G.nodes(data=True)],
        linewidths=0,
    )
    for n in label_nodes:
        x, y = pos[n]
        ax.text(
            x,
            y,
            wrap_label(G.nodes[n]["label"], max_chars=22),
            fontsize=label_size,
            ha="center",
            va="center",
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65),
        )


def _add_legends(ax, types_present, regions_present, fontsize=7):
    type_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6, color=TYPE_COLORS[t], label=t)
        for t in TYPE_COLORS if t in types_present
    ]
    region_handles = [
        Line2D([], [], color=REGION_COLORS[r], lw=2, label=r)
        for r in REGION_COLORS if r in regions_present
    ]
    first = ax.legend(
        handles=type_handles, title="Entity type", loc="upper left",
        fontsize=fontsize, title_fontsize=fontsize, frameon=False,
    )
    ax.add_artist(first)
    ax.legend(
        handles=region_handles, title="Edge: source region", loc="lower left",
        fontsize=fontsize, title_fontsize=fontsize, frameon=False,
    )

def wrap_label(text: str, max_chars: int = 20) -> str:
    """
    Wrap a label into multiple lines by inserting newlines every ~max_chars.
    Simple word-based wrapping.
    """
    if not text:
        return ""

    words = text.split()
    lines = []
    current = ""

    for w in words:
        if not current:
            current = w
        elif len(current) + 1 + len(w) <= max_chars:
            current += " " + w
        else:
            lines.append(current)
            current = w
    if current:
        lines.append(current)

    return "\n".join(lines)

def draw_hairball(
    nodes_path="data/kg_nodes.pkl",
    edges_path="data/kg_edges.pkl",
    output_path="kg_hairball.jpg",
    figsize=(14, 14),
    label_top_n=45,
    min_component_size=3,
):
    """Whole-graph overview. The KG is 1,774 nodes in 685 components, so a
    single spring layout over everything and a label on every node is an
    unreadable block of text — hence
    the packed per-component layout, hub-only labels, and dropping the 578
    isolated two-entity components, which otherwise fill most of the canvas
    with an uninformative lattice. `graph.html` (kg_viz.py) keeps all of
    them; set min_component_size=0 for the unfiltered version here too."""
    nodes, edges = _load(nodes_path, edges_path)
    full = _build_graph(nodes, edges)
    comps = list(nx.connected_components(full))
    G = full.subgraph(
        {n for c in comps if len(c) >= min_component_size for n in c}
    ).copy()
    omitted = len(comps) - nx.number_connected_components(G)
    print(
        f"Graph loaded: {full.number_of_nodes()} nodes, {full.number_of_edges()} edges; "
        f"drawing {G.number_of_nodes()} nodes in components of >= {min_component_size} "
        f"({omitted} smaller components omitted)"
    )

    pos = component_layout(G)
    degrees = dict(G.degree())
    hubs = sorted(degrees, key=degrees.get, reverse=True)[:label_top_n]

    fig, ax = plt.subplots(figsize=figsize, dpi=400)
    ax.axis("off")
    _draw_graph(
        G,
        pos,
        ax,
        node_size=[6 + 9 * degrees[n] for n in G.nodes()],
        label_nodes=hubs,
        label_size=3.5,
    )
    _add_legends(
        ax,
        {d["type"] for _, d in G.nodes(data=True)},
        {d["region"] for _, _, d in G.edges(data=True)},
    )
    ax.set_title(
        f"Knowledge graph — {full.number_of_nodes()} entities, {len(edges)} relations "
        f"({full.number_of_edges()} unique connections drawn — entity pairs linked by more than "
        f"one relation collapse to a single line), {len(comps)} components. Shown: the "
        f"{nx.number_connected_components(G)} components of {min_component_size}+ entities "
        f"({G.number_of_nodes()} entities, {G.number_of_edges()} connections); "
        f"top {len(hubs)} hubs labelled, {omitted} smaller components omitted.",
        fontsize=8,
    )

    _save_with_hub_marker(fig, ax, pos, [hubs[0], *G.neighbors(hubs[0])], hubs[0], output_path)
    plt.close(fig)
    print(f"Saved hairball visualization to {output_path}")


def _save_with_hub_marker(fig, ax, pos, zoomed_nodes, hub, output_path, pad=0.01):
    """Save the figure and, alongside it, where the nodes `draw_zoomed_subgraph`
    zooms into landed, as fractions of the saved image. `kg_composite.py` draws
    its callout box from that, so the box frames the actual zoomed region
    instead of a hardcoded guess."""
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())  # inches, what bbox_inches="tight" saves
    px = [ax.transData.transform(pos[n]) for n in zoomed_nodes]
    fx = [(x / fig.dpi - bbox.x0) / bbox.width for x, _ in px]
    fy = [(bbox.y1 - y / fig.dpi) / bbox.height for _, y in px]  # image fractions count from the top
    marker = {
        "hub": hub,
        "x0": min(fx) - pad, "x1": max(fx) + pad,
        "y0": min(fy) - pad, "y1": max(fy) + pad,
    }
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    Path(output_path).with_suffix(".hub.json").write_text(json.dumps(marker, indent=2))

def draw_zoomed_subgraph(
    nodes_path="data/kg_nodes.pkl",
    edges_path="data/kg_edges.pkl",
    output_path="kg_zoom.jpg",
    figsize=(6, 6),
    top_k=1,         # number of highest-degree nodes to include
):
    nodes, edges = _load(nodes_path, edges_path)
    G = _build_graph(nodes, edges)
    print(f"[Zoom] Full graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # ---- Select top-K highest-degree nodes ----
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, d in sorted_nodes[:top_k]]

    print(f"[Zoom] Selected {len(top_nodes)} top-degree nodes")

    # ---- Build a zoom subgraph = hubs + neighbors ----
    zoom_nodes = set(top_nodes)
    for n in top_nodes:
        zoom_nodes.update(G.neighbors(n))

    H = G.subgraph(zoom_nodes).copy()
    print(f"[Zoom] Subgraph: {H.number_of_nodes()} nodes, {H.number_of_edges()} edges")

    # ---- Layout ----
    pos = nx.spring_layout(
        H,
        k=0.05,            # more spacing than main hairball
        iterations=300,
        seed=42,
    )

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=figsize, dpi=400)
    ax.axis("off")

    _draw_graph(
        H,
        pos,
        ax,
        node_size=60,
        label_nodes=list(H.nodes()),
        label_size=5,
        edge_width=0.9,
        edge_alpha=0.6,
    )
    nx.draw_networkx_edge_labels(
        H,
        pos,
        ax=ax,
        edge_labels={(u, v): d["relation"] for u, v, d in H.edges(data=True)},
        font_size=3.5,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6),
    )
    _add_legends(
        ax,
        {d["type"] for _, d in H.nodes(data=True)},
        {d["region"] for _, _, d in H.edges(data=True)},
        fontsize=5,
    )
    ax.set_title(
        "Zoom: " + ", ".join(G.nodes[n]["label"] for n in top_nodes) + " and its 1-hop neighbourhood",
        fontsize=7,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=400, bbox_inches="tight")
    plt.close(fig)

    print(f"[Zoom] Saved zoomed subgraph to {output_path}")


if __name__ == "__main__":
    draw_hairball()
    draw_zoomed_subgraph()

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
from pyvis.network import Network

from .graph_build import KGNode, KGEdge


# Cyber/SMB entity type color mapping. Shared by every KG figure
# (kg_hairball.py, kg_fusion_viz.py) so one entity type reads the same colour
# across the interactive graph, the static hairball and the fusion overlay.
TYPE_COLORS = {
    "Organization": "#4E79A7",
    "GovernmentBody": "#F28E2B",
    "PolicyOrRegulation": "#E15759",
    "ThreatOrAttack": "#76B7B2",
    "Vulnerability": "#59A14F",
    "ControlOrMeasure": "#EDC948",
    "AssetOrData": "#B07AA1",
    "ImpactOrOutcome": "#FF9DA7",
    "Other": "#9C9C9C",
}

# Provenance colours, keyed by the region codes used throughout the project
# (same codes as test_qas.csv's `region` column).
REGION_COLORS = {
    "AU": "#4E79A7",
    "US": "#E15759",
    "UK": "#59A14F",
    "CA": "#F28E2B",
    "EU": "#B07AA1",
    "XC": "#76B7B2",
}


def region_of(source_doc: str) -> str:
    """Region a source document belongs to. Non-Australian documents are
    named `{region}_{publisher}_{short-title}_{year}.pdf`; the Australian
    PDFs keep their publisher filenames, so anything without a known region
    prefix is AU."""
    prefix = (source_doc or "").split("_", 1)[0].upper()
    return prefix if prefix in REGION_COLORS else "AU"


def component_layout(G: nx.Graph, seed: int = 42, row_width: float | None = None) -> Dict[str, Tuple[float, float]]:
    """Positions for a graph that is mostly small disconnected pieces (the KG is
    685 components over 1,774 nodes). A single spring_layout over all of them
    piles every small component into one central blob; instead lay each
    component out on its own and shelf-pack them largest-first, so component
    structure is visible rather than overplotted."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    if row_width is None:
        # Shelf width that lands the packed result on a roughly square canvas:
        # each component occupies a (2*sqrt(n))^2 box, so the total side is the
        # root of their summed area, with headroom for the inter-component gaps.
        row_width = 1.3 * (sum(4 * len(c) for c in comps) ** 0.5)

    pos: Dict[str, Tuple[float, float]] = {}
    x = y = shelf_height = 0.0

    for comp in comps:
        sub = G.subgraph(comp)
        size = max(len(comp) ** 0.5, 1.0)  # area-proportional box for the component
        local = nx.spring_layout(sub, k=0.5, iterations=200, seed=seed)

        if x > 0 and x + 2 * size > row_width:  # start a new shelf
            x = 0.0
            y -= shelf_height + 0.6
            shelf_height = 0.0

        for node, (lx, ly) in local.items():
            pos[node] = (x + size + lx * size, y - size + ly * size)

        x += 2 * size + 0.6
        shelf_height = max(shelf_height, 2 * size)

    return pos


def build_kg_visualization(
    nodes_path: str = "data/kg_nodes.pkl",
    edges_path: str = "data/kg_edges.pkl",
    output_html: str = "graph.html",
    max_nodes: int = 3000,
):
    """
    Build an interactive KG visualization using pyvis.
    max_nodes: limit number of nodes for readability; if too big, keep the
    highest-degree nodes (the KG's 1,774 nodes are all kept at the default).
    """
    nodes_file = Path(nodes_path)
    edges_file = Path(edges_path)

    if not nodes_file.exists() or not edges_file.exists():
        raise FileNotFoundError(
            f"KG node/edge files not found. Expected {nodes_file} and {edges_file}. "
            "Run `python -m src.graph_build` first."
        )

    with nodes_file.open("rb") as f:
        nodes: Dict[str, KGNode] = pickle.load(f)
    with edges_file.open("rb") as f:
        edges: List[KGEdge] = pickle.load(f)

    print(f"Loaded {len(nodes)} nodes and {len(edges)} edges for visualization")

    if len(nodes) > max_nodes:
        # Degree-based, not dict-order: taking the first N insertion-ordered
        # nodes drops edges essentially at random (43% of them on this KG).
        degree: Dict[str, int] = {nid: 0 for nid in nodes}
        for e in edges:
            for nid in (e.source_id, e.target_id):
                if nid in degree:
                    degree[nid] += 1
        keep_ids = set(sorted(degree, key=degree.get, reverse=True)[:max_nodes])
        nodes = {nid: n for nid, n in nodes.items() if nid in keep_ids}
        edges = [e for e in edges if e.source_id in keep_ids and e.target_id in keep_ids]
        print(f"Kept the {len(nodes)} highest-degree nodes and {len(edges)} edges")

    # Positions are precomputed and physics disabled: vis.js's own force
    # simulation over ~1.8k nodes leaves the page unusable for tens of seconds
    # and still ends up with the small components overlapping.
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for e in edges:
        if e.source_id in nodes and e.target_id in nodes:
            G.add_edge(e.source_id, e.target_id)
    pos = component_layout(G)
    scale = 90.0

    net = Network(
        height="800px",
        width="100%",
        bgcolor="#111111",
        font_color="white",
        notebook=False,
        directed=True,
    )

    # Add nodes
    for node in nodes.values():
        x, y = pos[node.id]
        net.add_node(
            node.id,
            label=node.name,
            title=f"Type: {node.type}",
            color=TYPE_COLORS.get(node.type, TYPE_COLORS["Other"]),
            x=x * scale,
            y=y * scale,
            physics=False,
        )

    # Add edges
    for edge in edges:
        if edge.source_id not in nodes or edge.target_id not in nodes:
            continue
        net.add_edge(
            edge.source_id,
            edge.target_id,
            title=(
                f"{edge.relation} (region: {region_of(edge.source_doc)}, "
                f"doc: {edge.source_doc}, chunk: {edge.chunk_id})"
            ),
            label=edge.relation,
            color=REGION_COLORS[region_of(edge.source_doc)],
            physics=False,
        )

    net.toggle_physics(False)
    # Defaults that fight the region-coloured edges and the fixed layout:
    # inherited colours would repaint every edge with its source node's colour,
    # and "dynamic" smoothing routes edges via support nodes that only move
    # while the physics simulation runs.
    net.inherit_edge_colors(False)
    net.set_edge_smooth("continuous")
    net.write_html(output_html)
    _inject_legend(Path(output_html))
    print(f"Saved KG visualization to {output_html}")


def _inject_legend(html_path: Path):
    """pyvis has no legend of its own — without one, the entity-type colours
    and the region-coloured edges are unreadable. Append a fixed-position
    legend box to the generated page."""
    swatches = "".join(
        f'<div><span style="background:{c}"></span>{t}</div>'
        for t, c in TYPE_COLORS.items()
    )
    edges = "".join(
        f'<div><span style="background:{c}"></span>{r}</div>'
        for r, c in REGION_COLORS.items()
    )
    legend = f"""
<div id="kg-legend" style="position:fixed;top:10px;left:10px;z-index:999;
  background:rgba(17,17,17,0.85);color:#eee;font:12px sans-serif;
  padding:10px 12px;border:1px solid #444;border-radius:6px;">
  <b>Entity type</b>{swatches}
  <b style="display:block;margin-top:8px">Edge: source region</b>{edges}
  <style>#kg-legend span{{display:inline-block;width:11px;height:11px;
    margin-right:6px;border-radius:2px;vertical-align:middle}}
    #kg-legend div{{margin-top:3px}}</style>
</div>"""
    html = html_path.read_text(encoding="utf-8")
    html_path.write_text(html.replace("</body>", legend + "\n</body>"), encoding="utf-8")


if __name__ == "__main__":
    build_kg_visualization()

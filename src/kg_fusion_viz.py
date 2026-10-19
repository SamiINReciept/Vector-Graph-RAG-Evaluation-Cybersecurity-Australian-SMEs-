from __future__ import annotations

"""Query-centric visualisation of the hybrid pipeline.

Unlike kg_viz/kg_hairball, which draw the graph on its own, this runs one
question through HybridRAG and overlays the trace on the knowledge graph: the
entities the vector branch anchored, the 1-hop expansion the graph branch added
around them, which retrieved facts survived fusion into the final context, and
the documents that evidence came from. It is what shows the *role* graph
knowledge plays in the hybrid pipeline.

Needs a running Neo4j and a GPU (it loads the model and answers the question
for real — there is no cached trace).
"""

import json
import math
import pickle
import textwrap
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from .hybrid_rag import HybridRAG
from .kg_viz import TYPE_COLORS, REGION_COLORS, region_of

# Q3 of data/test_qas.csv. Picked as the worked example because both graph
# prongs and both branches contribute: the vector branch anchors "Phishing" and
# its neighbours, the graph branch expands them, and the evidence that reaches
# the context spans all five regions of the corpus.
DEFAULT_QUESTION = (
    "What types of scams do cybercriminals use to target small businesses, "
    "and what are the goals of these scams?"
)

CONTEXT_COLOR = "#C0392B"   # evidence that survived fusion into the final context
DROPPED_COLOR = "#B0B0B0"   # retrieved, but not used


def _entity_types(nodes_path: str = "data/kg_nodes.pkl") -> Dict[str, str]:
    """name (lowercased) -> entity type, from the KG pickles. Neo4j facts carry
    names only, and the type is what every KG figure colours by."""
    with open(nodes_path, "rb") as f:
        nodes = pickle.load(f)
    return {n.name.lower(): n.type for n in nodes.values()}


def build_trace(result: dict, rag: HybridRAG) -> dict:
    """Flatten HybridRAG.answer's output into what the figure draws: one record
    per retrieved fact (which prong found it, whether it reached the context,
    its verbalisation and source document) plus the vector side."""
    used_graph = {i.text for i in result["fused_evidence"] if i.origin == "graph"}
    used_vector = {i.text for i in result["fused_evidence"] if i.origin == "vector"}
    intent_keys = {(f.head, f.relation, f.tail) for f in result["intent_facts"]}

    facts = []
    for f in result["facts"]:
        text, source_doc = rag._verbalize_fact(f)
        facts.append({
            "head": f.head,
            "relation": f.relation,
            "tail": f.tail,
            "prong": "intent" if (f.head, f.relation, f.tail) in intent_keys else "expansion",
            "in_context": text in used_graph,
            "text": text,
            "source_doc": source_doc,
        })

    chunks = [
        {
            "chunk_id": c.chunk_id,
            "doc_name": c.doc_name,
            "text": c.text,
            "score": c.score,
            "in_context": c.text in used_vector,
        }
        for c in result["contexts"]
    ]

    return {
        "question": result["question"],
        "answer": result["answer"],
        "fusion_strategy": result["fusion_strategy"],
        "intent": asdict(result["intent"]),
        "anchor_entities": result["anchor_entities"],
        "facts": facts,
        "chunks": chunks,
        "latency_total": result["latency_total"],
    }


def build_overlay_graph(trace: dict, types: Dict[str, str]) -> nx.DiGraph:
    """Entities and facts from the trace, plus a node per source document.

    Documents attach to the entities they account for: a retrieved chunk to
    every anchor entity whose name it mentions (that mention is exactly what
    anchored it), a graph fact's document to that fact's head entity.
    """
    G = nx.DiGraph()
    anchors = {a.lower() for a in trace["anchor_entities"]}

    def add_entity(name: str):
        if name not in G:
            G.add_node(
                name,
                kind="entity",
                type=types.get(name.lower(), "Other"),
                anchored=name.lower() in anchors,
            )

    for fact in trace["facts"]:
        add_entity(fact["head"])
        add_entity(fact["tail"])
        G.add_edge(
            fact["head"],
            fact["tail"],
            kind="fact",
            relation=fact["relation"],
            prong=fact["prong"],
            in_context=fact["in_context"],
        )
        if fact["in_context"] and fact["source_doc"]:
            doc = f"doc::{fact['source_doc']}"
            G.add_node(doc, kind="doc", doc=fact["source_doc"], region=region_of(fact["source_doc"]))
            G.add_edge(doc, fact["head"], kind="provenance")

    for chunk in trace["chunks"]:
        if not chunk["in_context"]:
            continue
        doc = f"doc::{chunk['doc_name']}"
        G.add_node(doc, kind="doc", doc=chunk["doc_name"], region=region_of(chunk["doc_name"]))
        lowered = chunk["text"].lower()
        for name in trace["anchor_entities"]:
            if name in G and name.lower() in lowered:
                G.add_edge(doc, name, kind="provenance")

    return G


def _short_doc(doc: str, width: int = 34) -> str:
    """Elide the middle, not the tail: these filenames end in the year, and
    several differ only there (xc_oecd_d4sme-policy-highlights_2024/_2025)."""
    stem = Path(doc).stem
    if len(stem) <= width:
        return stem
    head = width - 10
    return stem[:head] + "…" + stem[-9:]


def _separate(pos, nodes, min_dist: float = 0.14, rounds: int = 60):
    """Push apart nodes that landed on top of each other. The spring layout
    parks a hub's leaves at nearly the same point, and their labels then
    overprint each other — no amount of resolution fixes that."""
    for _ in range(rounds):
        moved = False
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                dist = math.hypot(dx, dy)
                if dist >= min_dist:
                    continue
                # Identical positions have no direction to push along; nudge
                # along x so the next round has something to work with.
                dx, dy = (dx / dist, dy / dist) if dist > 1e-9 else (1.0, 0.0)
                shift = (min_dist - dist) / 2
                pos[a] = (pos[a][0] + dx * shift, pos[a][1] + dy * shift)
                pos[b] = (pos[b][0] - dx * shift, pos[b][1] - dy * shift)
                moved = True
        if not moved:
            return


def _layout(G: nx.DiGraph, entities: List[str], docs: List[str], radius: float = 1.45):
    """Entities laid out freely, documents on a ring around them at the angle
    of the entities they point at. Letting the documents take part in the
    spring layout instead buries the provenance links under the facts."""
    pos = nx.spring_layout(G.subgraph(entities), k=0.6, iterations=400, seed=7)
    _separate(pos, entities)

    def preferred_angle(doc):
        linked = [pos[n] for n in G.successors(doc) if n in pos]
        if not linked:
            return 0.0
        x = sum(p[0] for p in linked) / len(linked)
        y = sum(p[1] for p in linked) / len(linked)
        return math.atan2(y, x)

    # Evenly spaced slots, assigned in angular order, so documents sit near
    # their entities without two of them landing on top of each other.
    for slot, doc in enumerate(sorted(docs, key=preferred_angle)):
        angle = 2 * math.pi * slot / max(len(docs), 1)
        pos[doc] = (radius * math.cos(angle), radius * math.sin(angle))
    return pos


def draw_overlay(trace: dict, G: nx.DiGraph, output_path: str, figsize=(17, 13), dpi=200):
    entities = [n for n, d in G.nodes(data=True) if d["kind"] == "entity"]
    docs = [n for n, d in G.nodes(data=True) if d["kind"] == "doc"]

    pos = _layout(G, entities, docs)

    fig, (ax, ax_text) = plt.subplots(
        2, 1, figsize=figsize, dpi=dpi, gridspec_kw={"height_ratios": [5, 1]}
    )
    ax.axis("off")
    ax_text.axis("off")

    def edges_of(kind, **match):
        return [
            (u, v) for u, v, d in G.edges(data=True)
            if d["kind"] == kind and all(d.get(k) == val for k, val in match.items())
        ]

    # Provenance: document -> entity it accounts for.
    nx.draw_networkx_edges(
        G, pos, ax=ax, edgelist=edges_of("provenance"),
        edge_color="#8E8E8E", style="dotted", width=0.8, alpha=0.7, arrows=False,
    )
    # Facts, split by prong (how it was retrieved) and by whether fusion kept it.
    for prong, style in (("intent", "solid"), ("expansion", "dashed")):
        for in_context, color, width in ((False, DROPPED_COLOR, 0.9), (True, CONTEXT_COLOR, 2.2)):
            nx.draw_networkx_edges(
                G, pos, ax=ax,
                edgelist=edges_of("fact", prong=prong, in_context=in_context),
                edge_color=color, style=style, width=width, alpha=0.9,
                arrows=True, arrowsize=9, node_size=320,
            )
    nx.draw_networkx_edge_labels(
        G, pos, ax=ax,
        edge_labels={
            (u, v): d["relation"] for u, v, d in G.edges(data=True)
            if d["kind"] == "fact" and d["in_context"]
        },
        font_size=5, font_color=CONTEXT_COLOR,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7),
    )

    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=entities, node_size=320,
        node_color=[TYPE_COLORS.get(G.nodes[n]["type"], TYPE_COLORS["Other"]) for n in entities],
        edgecolors=["#111111" if G.nodes[n]["anchored"] else "none" for n in entities],
        linewidths=[2.0 if G.nodes[n]["anchored"] else 0 for n in entities],
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=docs, node_size=260, node_shape="s",
        node_color="white",
        edgecolors=[REGION_COLORS[G.nodes[n]["region"]] for n in docs], linewidths=2.0,
    )

    for n in entities:
        x, y = pos[n]
        ax.text(x, y - 0.045, "\n".join(textwrap.wrap(n, 26)), fontsize=5.5, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65))
    for n in docs:
        x, y = pos[n]
        d = G.nodes[n]
        ax.text(x, y - 0.05, f"[{d['region']}] " + "\n".join(textwrap.wrap(_short_doc(d["doc"]), 26)),
                fontsize=5.5, ha="center", va="top", color="#333333",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

    _add_legends(ax, G, entities, docs)

    n_ctx = sum(1 for _, _, d in G.edges(data=True) if d["kind"] == "fact" and d["in_context"])
    n_intent = sum(1 for f in trace["facts"] if f["prong"] == "intent")
    n_expansion = sum(1 for f in trace["facts"] if f["prong"] == "expansion")
    n_anchors_drawn = sum(1 for n in entities if G.nodes[n]["anchored"])
    ax.set_title(
        f"Hybrid retrieval, one question — {len(trace['anchor_entities'])} entities anchored by the "
        f"vector branch ({n_anchors_drawn} of them expanded in the graph and shown), "
        f"{n_intent} intent-driven + {n_expansion} entity-anchored facts retrieved, "
        f"{n_ctx} kept by {trace['fusion_strategy'].upper()} fusion into the final context",
        fontsize=10,
    )

    used_v = sum(1 for c in trace["chunks"] if c["in_context"])
    ax_text.text(
        0, 1,
        "Q: " + "\n   ".join(textwrap.wrap(trace["question"], 150)) + "\n\n"
        "A: " + "\n   ".join(textwrap.wrap(trace["answer"], 150)) + "\n\n"
        f"Final context: {n_ctx} graph facts + {used_v}/{len(trace['chunks'])} vector chunks; "
        f"fusion strategy {trace['fusion_strategy']}; total latency {trace['latency_total']:.1f}s",
        fontsize=7.5, va="top", family="monospace",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fusion overlay to {output_path}")


def _add_legends(ax, G, entities, docs):
    types_present = {G.nodes[n]["type"] for n in entities}
    regions_present = {G.nodes[n]["region"] for n in docs}
    role = [
        Line2D([], [], color=CONTEXT_COLOR, lw=2.2, label="fact kept in final context"),
        Line2D([], [], color=DROPPED_COLOR, lw=1.0, label="fact retrieved, dropped by fusion"),
        Line2D([], [], color="#555555", lw=1.2, linestyle="solid", label="intent-driven Cypher (prong a)"),
        Line2D([], [], color="#555555", lw=1.2, linestyle="dashed", label="entity-anchored expansion (prong b)"),
        Line2D([], [], color="#8E8E8E", lw=0.8, linestyle="dotted", label="source document → entity"),
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#DDDDDD",
               markeredgecolor="#111111", markeredgewidth=2, label="entity anchored by vector branch"),
        Line2D([], [], marker="s", linestyle="", markersize=7, markerfacecolor="white",
               markeredgecolor="#555555", markeredgewidth=2, label="source document (colour = region)"),
    ]
    legends = [
        ax.legend(handles=role, title="Hybrid pipeline", loc="upper left",
                  fontsize=6, title_fontsize=6.5, frameon=False),
        ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=6,
                                  color=TYPE_COLORS[t], label=t)
                           for t in TYPE_COLORS if t in types_present],
                  title="Entity type", loc="upper right",
                  fontsize=6, title_fontsize=6.5, frameon=False),
        ax.legend(handles=[Line2D([], [], marker="s", linestyle="", markersize=6,
                                  markerfacecolor="white", markeredgecolor=REGION_COLORS[r],
                                  markeredgewidth=2, label=r)
                           for r in REGION_COLORS if r in regions_present],
                  title="Document region", loc="lower right",
                  fontsize=6, title_fontsize=6.5, frameon=False),
    ]
    for legend in legends[:-1]:
        ax.add_artist(legend)


def build_fusion_visualization(
    config_path: str = "config/vector_llama.yaml",
    question: str = DEFAULT_QUESTION,
    output_path: str = "results/figures/fig6_fusion_kg_overlay.png",
    trace_path: str | None = None,
    nodes_path: str = "data/kg_nodes.pkl",
):
    rag = HybridRAG(config_path)
    result = rag.answer(question)
    trace = build_trace(result, rag)

    trace_file = Path(trace_path or Path(output_path).with_suffix(".trace.json"))
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    trace_file.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    print(f"Saved fusion trace to {trace_file}")

    G = build_overlay_graph(trace, _entity_types(nodes_path))
    draw_overlay(trace, G, output_path)
    return trace


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query-centric hybrid fusion KG visualisation")
    parser.add_argument("--config", type=str, default="config/vector_llama.yaml")
    parser.add_argument("--question", type=str, default=DEFAULT_QUESTION)
    parser.add_argument(
        "--out", type=str, default="results/figures/fig6_fusion_kg_overlay.png"
    )
    parser.add_argument(
        "--trace", type=str, default=None,
        help="Where to write the JSON trace (default: alongside --out)",
    )
    args = parser.parse_args()

    build_fusion_visualization(args.config, args.question, args.out, args.trace)

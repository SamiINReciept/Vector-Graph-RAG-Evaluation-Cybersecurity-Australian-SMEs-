from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from neo4j import GraphDatabase

from .config_loader import load_config
from .triple_schema import ALLOWED_REL_TYPES, normalize_entity_type
from .graph_build import KGNode, KGEdge


def normalize_entity(name: str, ent_type: str) -> Tuple[str, str, str]:
    """
    Normalize entity name & type, and produce a node_id (name|type — must match
    the Neo4j MERGE key below, or the two diverge).
    """
    name = (name or "").strip()
    if not name:
        name = "UNKNOWN"

    simple_name = name.lower().strip()
    ent_type = normalize_entity_type(ent_type)

    node_id = f"{simple_name}|{ent_type}"
    return node_id, name, ent_type


def import_triples(
    cfg_path: str = "config/vector_qwen35.yaml",
    triples_path: str = "data/triples.json",
    nodes_out: str = "data/kg_nodes.pkl",
    edges_out: str = "data/kg_edges.pkl",
    clean: bool = False,
):
    """
    Import (already schema-gated — see src.triple_validate) triples from a JSON
    file into Neo4j and build the kg_nodes/kg_edges pickles used by kg_viz.py
    etc. Expected JSON structure:

    {
      "triples": [
        {
          "head": "...", "head_type": "...", "relation": "...",
          "tail": "...", "tail_type": "...",
          "source_document": "...",   # optional
          "chunk_id": "..."           # optional
        },
        ...
      ]
    }
    """
    cfg = load_config(cfg_path)

    triples_file = Path(triples_path)
    if not triples_file.exists():
        raise FileNotFoundError(f"Triples file not found at {triples_file.resolve()}.")

    print(f"Loading triples from {triples_file.resolve()}")
    with triples_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    raw_triples = data.get("triples", [])
    if not isinstance(raw_triples, list):
        raise ValueError(f"Expected 'triples' to be a list in {triples_path}")

    graph_cfg = cfg["graph"]
    driver = GraphDatabase.driver(
        graph_cfg["neo4j_uri"],
        auth=(graph_cfg["neo4j_user"], graph_cfg["neo4j_password"]),
    )

    nodes: Dict[str, KGNode] = {}
    edges: List[KGEdge] = []
    skipped_bad_relation = 0

    with driver.session() as session:
        if clean:
            print("--clean: wiping existing Neo4j graph (MATCH (n) DETACH DELETE n)")
            session.run("MATCH (n) DETACH DELETE n")

        for i, t in enumerate(raw_triples):
            head = (t.get("head") or "").strip()
            tail = (t.get("tail") or "").strip()
            rel = (t.get("relation") or "").strip().upper()
            head_type = t.get("head_type")
            tail_type = t.get("tail_type")
            source_doc = (t.get("source_document") or "unknown_source").strip()
            chunk_id = (t.get("chunk_id") or "").strip() or f"manual_triple_{i}"

            if not head or not tail:
                continue

            # Input is expected to already be schema-gated (src.triple_validate);
            # this is a defensive check — an out-of-schema relation here is
            # skipped and counted,
            # not coerced.
            if rel not in ALLOWED_REL_TYPES:
                skipped_bad_relation += 1
                continue

            head_id, head_name, head_type_norm = normalize_entity(head, head_type)
            tail_id, tail_name, tail_type_norm = normalize_entity(tail, tail_type)

            if head_id not in nodes:
                nodes[head_id] = KGNode(id=head_id, name=head_name, type=head_type_norm)
            if tail_id not in nodes:
                nodes[tail_id] = KGNode(id=tail_id, name=tail_name, type=tail_type_norm)

            edges.append(
                KGEdge(
                    source_id=head_id,
                    target_id=tail_id,
                    relation=rel,
                    source_doc=source_doc,
                    chunk_id=chunk_id,
                )
            )

            # MERGE on (name, type) together, so the Neo4j key matches the
            # pickle node_id (name|type) exactly and same-name-different-type
            # entities stay distinct.
            session.run(
                """
                MERGE (h:Entity {name: $head_name, type: $head_type})
                """,
                head_name=head_name,
                head_type=head_type_norm,
            )
            session.run(
                """
                MERGE (t:Entity {name: $tail_name, type: $tail_type})
                """,
                tail_name=tail_name,
                tail_type=tail_type_norm,
            )
            session.run(
                """
                MATCH (h:Entity {name: $head_name, type: $head_type})
                MATCH (t:Entity {name: $tail_name, type: $tail_type})
                MERGE (h)-[r:RELATION {type: $rel_type, source_doc: $source_doc, chunk_id: $chunk_id}]->(t)
                """,
                head_name=head_name,
                head_type=head_type_norm,
                tail_name=tail_name,
                tail_type=tail_type_norm,
                rel_type=rel,
                source_doc=source_doc,
                chunk_id=chunk_id,
            )

    driver.close()

    print(f"Imported triples into Neo4j. Nodes: {len(nodes)}, edges: {len(edges)}")
    if skipped_bad_relation:
        print(f"Skipped {skipped_bad_relation} triples with an out-of-schema relation (should be 0 for gated input).")

    out_nodes = Path(nodes_out)
    out_edges = Path(edges_out)
    out_nodes.parent.mkdir(parents=True, exist_ok=True)

    with out_nodes.open("wb") as f:
        pickle.dump(nodes, f)
    with out_edges.open("wb") as f:
        pickle.dump(edges, f)

    print(f"Saved KG nodes/edges to {out_nodes} and {out_edges}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vector_qwen35.yaml")
    parser.add_argument("--triples", default="data/triples.json")
    parser.add_argument("--nodes-out", default="data/kg_nodes.pkl")
    parser.add_argument("--edges-out", default="data/kg_edges.pkl")
    parser.add_argument("--clean", action="store_true", help="Wipe the Neo4j graph before importing")
    args = parser.parse_args()

    import_triples(
        cfg_path=args.config,
        triples_path=args.triples,
        nodes_out=args.nodes_out,
        edges_out=args.edges_out,
        clean=args.clean,
    )

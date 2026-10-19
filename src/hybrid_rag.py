from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .config_loader import load_config
from .llm_backend import LLMBackend, LLMConfig, EmbeddingBackend, EmbeddingConfig
from .vector_rag import VectorRAG, RetrievedChunk
from .graph_rag import GraphRAG, GraphFact, GraphIntent


# Relation -> readable verb phrase, used to verbalise a graph fact into a
# sentence when it has no curated supporting_sentence (see _verbalize_fact).
# Falls back to a generic underscore->space lowercasing for anything missing.
REL_PHRASES = {
    "TARGETS": "targets",
    "MITIGATES": "mitigates",
    "CAUSES": "causes",
    "LEADS_TO": "leads to",
    "REQUIRES": "requires",
    "APPLIES_TO": "applies to",
    "RESPONSIBLE_FOR": "is responsible for",
    "LOCATED_IN": "is located in",
    "RELATED_TO": "is related to",
    "VULNERABILITY": "has a vulnerability related to",
    "RECOMMENDS": "recommends",
}


def _relation_phrase(relation: str) -> str:
    return REL_PHRASES.get(relation, relation.replace("_", " ").lower())


@dataclass
class EvidenceItem:
    text: str
    source_doc: str
    origin: str        # "vector" | "graph"
    raw_score: float   # branch-native score (Chroma distance for vector, 0.0 for graph)
    rank: int           # 1-indexed rank within its own branch


_CHARS_PER_TOKEN = 4  # rough sizing heuristic only, not real tokenization

# Smallest context window across the 6 models (AutoConfig.max_position_embeddings,
# checked directly rather than assumed): Llama 3.1 8B 131072, Mistral 7B v0.3
# 32768, Qwen3 8B 40960, Qwen3.5 9B 262144, Ministral 3 8B 262144, Olmo 3 7B
# 65536. Mistral 7B v0.3 is the binding constraint, NOT Qwen3.5's 262144 —
# using the largest model's window here would silently starve Mistral's
# pipeline. Reserve ~1500 tokens for the prompt template + question +
# generation budget, then cap well below what's left so the same budget is
# safe (and comparable) across all 6 models.
_SMALLEST_CONTEXT_WINDOW_TOKENS = 32768  # Mistral 7B v0.3
_RESERVED_TOKENS = 1500
DEFAULT_CONTEXT_CHAR_BUDGET = min(
    12000,
    (_SMALLEST_CONTEXT_WINDOW_TOKENS - _RESERVED_TOKENS) * _CHARS_PER_TOKEN,
)


class HybridRAG:
    """
    Composes VectorRAG and GraphRAG rather than duplicating them, sharing
    one LLMBackend and one EmbeddingBackend (three 8-9B models resident at
    once would not fit). Two LLM calls per question — graph intent extraction,
    then final generation — same count as GraphRAG.

    The hybrid step is entity-anchored expansion: entity names found in the
    top vector chunks are expanded 1 hop in the graph, coupling the two
    branches instead of just running them side by side.
    """

    def __init__(
        self,
        cfg_path: str,
        llm: LLMBackend | None = None,
        embedder: EmbeddingBackend | None = None,
    ):
        self.cfg = load_config(cfg_path)

        if llm is not None:
            self.llm = llm
        else:
            self.llm = LLMBackend(LLMConfig(**self.cfg["llm"]))

        if embedder is not None:
            self.embedder = embedder
        else:
            self.embedder = EmbeddingBackend(EmbeddingConfig(**self.cfg["embedding"]))

        self.vector_rag = VectorRAG(cfg_path, llm=self.llm, embedder=self.embedder)
        self.graph_rag = GraphRAG(cfg_path, llm=self.llm)

        fusion_cfg = self.cfg.get("fusion", {})
        self.strategy = fusion_cfg.get("strategy", "rrf")
        self.rrf_k = fusion_cfg.get("rrf_k", 60)
        self.alpha = fusion_cfg.get("alpha", 0.5)
        self.min_per_branch = fusion_cfg.get("min_per_branch", 1)
        self.context_char_budget = fusion_cfg.get("context_char_budget", DEFAULT_CONTEXT_CHAR_BUDGET)

        self._cross_encoder = None  # lazy, only for strategy="rerank"

        # (head, relation, tail) -> {supporting_sentence, source_document}.
        # Neo4j's RELATION edges only carry type/source_doc/chunk_id (see
        # graph_import_triples.py) — supporting_sentence was never written to
        # the graph, so it's read back from the same source JSON the KG was
        # built from instead of changing the import/schema.
        self._triple_lookup = self._load_triple_lookup()

    @staticmethod
    def _load_triple_lookup(path: str = "data/triples.json") -> Dict[Tuple[str, str, str], Dict[str, str]]:
        p = Path(path)
        if not p.exists():
            return {}
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        lookup: Dict[Tuple[str, str, str], Dict[str, str]] = {}
        for t in data.get("triples", []):
            key = (
                (t.get("head") or "").strip(),
                (t.get("relation") or "").strip(),
                (t.get("tail") or "").strip(),
            )
            lookup[key] = {
                "supporting_sentence": t.get("supporting_sentence") or "",
                "source_document": t.get("source_document") or "",
            }
        return lookup

    def _verbalize_fact(self, fact: GraphFact) -> Tuple[str, str]:
        """(text, source_doc) for a graph fact — prefers its curated
        supporting_sentence when available (only ~30% of kept triples have
        one; LLM-extracted triples don't), else a templated sentence."""
        meta = self._triple_lookup.get((fact.head, fact.relation, fact.tail), {})
        supporting = meta.get("supporting_sentence")
        source_doc = meta.get("source_document", "")
        text = supporting or f"{fact.head} {_relation_phrase(fact.relation)} {fact.tail}."
        return text, source_doc

    # ---------- graph branch, prong (b): entity-anchored expansion ----------

    def _entity_anchored_facts(self, chunks: List[RetrievedChunk], limit: int) -> Tuple[List[GraphFact], List[str]]:
        """The actual hybrid coupling: entities whose names appear in the top
        vector chunks' text, expanded 1 hop — anchored on what vector
        retrieval found relevant, not on the question's own keywords (that's
        the intent-driven prong). Returns the facts and the anchor entity
        names they were expanded from."""
        if not chunks:
            return [], []
        chunk_text = " ".join(c.text for c in chunks).lower()
        # >=4 chars guards against short/common entity names matching almost
        # any chunk (same length heuristic graph_rag.py already uses for
        # question-keyword extraction).
        names = [n for n in self.graph_rag._entity_names() if n and len(n) >= 4]
        matched = [n for n in names if n.lower() in chunk_text]
        if not matched:
            return [], []
        cypher = """
MATCH (e:Entity)
WHERE e.name IN $names
MATCH (e)-[r:RELATION]-(other:Entity)
WITH startNode(r) AS h, r, endNode(r) AS t
RETURN DISTINCT h.name AS head, r.type AS relation, t.name AS tail
LIMIT $limit
""".strip()
        return self.graph_rag.run_cypher(cypher, {"names": matched, "limit": limit}), matched

    # ---------- fusion strategies ----------

    def _rrf_fuse(self, vector_items: List[EvidenceItem], graph_items: List[EvidenceItem]) -> List[EvidenceItem]:
        pool = vector_items + graph_items
        return sorted(pool, key=lambda i: 1.0 / (self.rrf_k + i.rank), reverse=True)

    def _weighted_fuse(self, vector_items: List[EvidenceItem], graph_items: List[EvidenceItem]) -> List[EvidenceItem]:
        def norm(items: List[EvidenceItem], key) -> Dict[int, float]:
            vals = [key(i) for i in items]
            lo, hi = min(vals, default=0.0), max(vals, default=0.0)
            span = hi - lo
            return {id(i): (1.0 if span == 0 else (key(i) - lo) / span) for i in items}

        # Vector: higher (1 - distance) is better. Graph has no native
        # relevance score, so rank stands in for one (best rank -> highest
        # normalized value) — the interpretable baseline this strategy is for.
        v_norm = norm(vector_items, lambda i: 1.0 - i.raw_score)
        g_norm = norm(graph_items, lambda i: -i.rank)

        scored = [(self.alpha * v_norm[id(i)], i) for i in vector_items]
        scored += [((1 - self.alpha) * g_norm[id(i)], i) for i in graph_items]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [i for _, i in scored]

    def _rerank_fuse(self, question: str, vector_items: List[EvidenceItem], graph_items: List[EvidenceItem]) -> List[EvidenceItem]:
        pool = vector_items + graph_items
        if not pool:
            return []
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
        pairs = [(question, i.text) for i in pool]
        scores = self._cross_encoder.predict(pairs)
        order = np.argsort(-np.array(scores))
        return [pool[i] for i in order]

    def _fuse(self, question: str, vector_items: List[EvidenceItem], graph_items: List[EvidenceItem]) -> List[EvidenceItem]:
        if self.strategy == "weighted":
            return self._weighted_fuse(vector_items, graph_items)
        if self.strategy == "rerank":
            return self._rerank_fuse(question, vector_items, graph_items)
        return self._rrf_fuse(vector_items, graph_items)

    # ---------- context construction ----------

    @staticmethod
    def _format_line(item: EvidenceItem) -> str:
        if item.source_doc:
            return f"- {item.text} (source: {item.source_doc})"
        return f"- {item.text}"

    def _build_context(
        self,
        fused: List[EvidenceItem],
        vector_items: List[EvidenceItem],
        graph_items: List[EvidenceItem],
    ) -> Tuple[str, List[EvidenceItem]]:
        used: List[EvidenceItem] = []
        budget = self.context_char_budget
        for item in fused:
            line = self._format_line(item)
            if len(line) > budget:
                continue
            used.append(item)
            budget -= len(line)
            if budget <= 0:
                break

        # Per-branch quota floor: if a branch that actually retrieved
        # something ended up with zero items in the selection, force its
        # single best item in (dropping the lowest-priority already-selected
        # items if needed) so one fusion strategy/tuning choice can't silently
        # degenerate the hybrid into a single-branch pipeline. Both branches'
        # missing items are collected first and appended together — handling
        # them one at a time could have the second branch's eviction step
        # drop the item the first branch just forced in.
        if self.min_per_branch > 0:
            missing = [
                branch_items[0]
                for branch_items, origin in ((vector_items, "vector"), (graph_items, "graph"))
                if branch_items and not any(u.origin == origin for u in used)
            ]
            if missing:
                needed = sum(len(self._format_line(m)) for m in missing)
                while used and needed > budget:
                    dropped = used.pop()
                    budget += len(self._format_line(dropped))
                for m in missing:
                    used.append(m)
                    budget -= len(self._format_line(m))

        graph_lines = [self._format_line(u) for u in used if u.origin == "graph"]
        vector_lines = [self._format_line(u) for u in used if u.origin == "vector"]
        blocks = []
        if graph_lines:
            blocks.append("STRUCTURED FACTS:\n" + "\n".join(graph_lines))
        if vector_lines:
            blocks.append("SOURCE PASSAGES:\n" + "\n".join(vector_lines))
        return "\n\n".join(blocks), used

    def build_prompt(self, question: str, context_block: str) -> str:
        return f"""You are a helpful assistant for a question-answering task about
cybersecurity and small business digital resilience.

RULES:
- Answer ONLY using the given evidence below.
- Give a SINGLE, concise answer in 1-3 sentences.
- Do NOT explain your reasoning.
- Do NOT mention chunks, documents, facts, or context explicitly.
- If the evidence is insufficient, say exactly:
  "I do not have enough information to answer this question."
- Do NOT say things like "I do not have enough information" more than once.
- Answer in English.
Your entire reply must be just the final answer.

EVIDENCE:
{context_block}

QUESTION:
{question}

ANSWER:
"""

    # ---------- top-level ----------

    def answer(
        self,
        question: str,
        vector_top_k: int = 8,
        graph_max_facts: int = 25,
        entity_expansion_limit: int = 15,
    ) -> Dict[str, Any]:
        t0 = time.time()

        # Step 1: graph intent (1 LLM call, reused from GraphRAG), with
        # fuzzy/acronym keyword expansion applied before querying.
        intent = self.graph_rag.extract_intent(question)
        intent = GraphIntent(
            head_type=intent.head_type,
            tail_type=intent.tail_type,
            relations=intent.relations,
            head_keywords=self.graph_rag._fuzzy_expand_keywords(intent.head_keywords),
            tail_keywords=self.graph_rag._fuzzy_expand_keywords(intent.tail_keywords),
        )

        # Step 2a: vector branch (no LLM call)
        chunks = self.vector_rag.retrieve(question, top_k=vector_top_k)

        # Step 2b: graph branch, two-pronged — (a) intent-driven deterministic
        # Cypher, (b) entity-anchored expansion seeded by the vector branch.
        cypher, params = self.graph_rag.build_cypher(intent, limit=graph_max_facts)
        intent_facts = self.graph_rag.run_cypher(cypher, params)
        expansion_facts, anchor_entities = self._entity_anchored_facts(chunks, limit=entity_expansion_limit)
        seen = {(f.head, f.relation, f.tail) for f in intent_facts}
        graph_facts = intent_facts + [
            f for f in expansion_facts if (f.head, f.relation, f.tail) not in seen
        ]
        t1 = time.time()

        # Step 3: common evidence representation
        vector_items = [
            EvidenceItem(text=c.text, source_doc=c.doc_name, origin="vector", raw_score=c.score, rank=i + 1)
            for i, c in enumerate(chunks)
        ]
        graph_items = []
        for i, f in enumerate(graph_facts):
            text, source_doc = self._verbalize_fact(f)
            graph_items.append(
                EvidenceItem(text=text, source_doc=source_doc, origin="graph", raw_score=0.0, rank=i + 1)
            )

        # Step 4: fusion / ranking
        fused = self._fuse(question, vector_items, graph_items)

        # Step 5: context construction (labelled blocks, char-budget capped)
        context_block, used_items = self._build_context(fused, vector_items, graph_items)
        t2 = time.time()

        # Step 6: generation (1 LLM call)
        answer_text = self.llm.generate(self.build_prompt(question, context_block))
        t3 = time.time()

        return {
            "question": question,
            "answer": answer_text.strip(),
            "intent": intent,
            "contexts": chunks,
            "facts": graph_facts,
            # The two graph prongs kept apart, for kg_fusion_viz.py — `facts`
            # above is still their de-duplicated union, as everything else
            # downstream expects.
            "intent_facts": intent_facts,
            "expansion_facts": expansion_facts,
            "anchor_entities": anchor_entities,
            "fused_evidence": used_items,
            "fusion_strategy": self.strategy,
            "latency_retrieval": t1 - t0,
            "latency_fusion": t2 - t1,
            "latency_generation": t3 - t2,
            "latency_total": t3 - t0,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hybrid Graph-Vector RAG demo")
    parser.add_argument(
        "--config", type=str, default="config/vector_mistral.yaml",
        help="Path to YAML config (must contain llm + embedding + vector_store + graph + fusion sections)",
    )
    parser.add_argument(
        "--question", type=str,
        default="Which cyber security controls help Australian small businesses mitigate phishing attacks?",
        help="Test question to ask via HybridRAG",
    )
    args = parser.parse_args()

    rag = HybridRAG(args.config)
    result = rag.answer(args.question)

    print("\n=== HYBRID RAG RESULT ===")
    print("Q:", result["question"])
    print(f"\nFusion strategy: {result['fusion_strategy']}")
    print(f"\nFacts retrieved (graph): {len(result['facts'])}, chunks retrieved (vector): {len(result['contexts'])}")
    print("\nFused evidence used in final context (origin, rank, score):")
    for item in result["fused_evidence"]:
        print(f"  [{item.origin}] rank={item.rank} score={item.raw_score:.4f} :: {item.text[:100]}")
    print("\nAnswer:\n", result["answer"])
    print(
        f"\nLatency: retrieval={result['latency_retrieval']:.2f}s "
        f"fusion={result['latency_fusion']:.2f}s "
        f"generation={result['latency_generation']:.2f}s "
        f"total={result['latency_total']:.2f}s"
    )

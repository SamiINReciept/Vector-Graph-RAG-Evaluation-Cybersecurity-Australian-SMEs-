from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase

from .config_loader import load_config
from .llm_backend import LLMBackend, LLMConfig
from .triple_schema import ALLOWED_ENTITY_TYPES, ALLOWED_REL_TYPES

# ALLOWED_ENTITY_TYPES / ALLOWED_REL_TYPES come from triple_schema (the
# single source of truth for the KG schema).


@dataclass
class GraphFact:
    head: str
    relation: str
    tail: str


@dataclass
class GraphIntent:
    head_type: Optional[str]
    tail_type: Optional[str]
    relations: List[str]
    head_keywords: List[str]
    tail_keywords: List[str]


def clean_answer_text(text: str, max_sentences: int = 4) -> str:
    """
    Post-process LLM output:
    - strip whitespace
    - keep only the first N sentences
    """
    text = text.strip()
    if not text:
        return text

    # crude sentence split: punctuation + whitespace
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return ""

    clipped = " ".join(sentences[:max_sentences])
    return clipped.strip()


class GraphRAG:
    """
    GraphRAG using:
      - LLM ONLY for semantic intent extraction (JSON)
      - deterministic Cypher templates (no NL->Cypher)
    """

    def __init__(self, cfg_path: str, llm: LLMBackend | None = None):
        self.cfg = load_config(cfg_path)

        # LLM backend — reuse a pre-loaded one if given (the evaluation harness
        # loads each model once), otherwise build our own from config.
        if llm is not None:
            self.llm = llm
        else:
            llm_cfg = LLMConfig(**self.cfg["llm"])
            self.llm = LLMBackend(llm_cfg)

        graph_cfg = self.cfg["graph"]
        self.driver = GraphDatabase.driver(
            graph_cfg["neo4j_uri"],
            auth=(graph_cfg["neo4j_user"], graph_cfg["neo4j_password"]),
        )

        # Cache of distinct entity names, built lazily on first fuzzy-keyword
        # lookup — one query per process, not per question.
        self._entity_names_cache: Optional[List[str]] = None

    # ---------- INTENT EXTRACTION (LLM) ----------

    def _intent_prompt(self, question: str) -> str:
        """
        Ask the LLM to map the question to:
        - head_type, tail_type
        - relations
        - head_keywords, tail_keywords
        """
        return f"""You are helping to query a small Neo4j knowledge graph about
cybersecurity and Australian small businesses.

GRAPH SCHEMA:

- Nodes use label: Entity
- Entity.type is one of:
  {", ".join(sorted(ALLOWED_ENTITY_TYPES))}

- Relationships use type: RELATION
- RELATION.type is one of:
  {", ".join(sorted(ALLOWED_REL_TYPES))}

Given the user's QUESTION, identify:

1) The most likely head entity type (head_type)
2) The most likely tail entity type (tail_type)
3) Which relation types are relevant (relations)
4) 0–3 keywords that should appear in head entity names (head_keywords)
5) 0–3 keywords that should appear in tail entity names (tail_keywords)

QUESTION:
\"\"\"{question}\"\"\"

Return a single JSON object with this exact structure:

{{
  "head_type": "ControlOrMeasure",
  "tail_type": "ThreatOrAttack",
  "relations": ["MITIGATES"],
  "head_keywords": [],
  "tail_keywords": ["phishing", "scam"]
}}

Rules:
- head_type and tail_type must be one of the allowed types above, or null if unsure.
- relations must be a list of allowed relation types, or an empty list.
- All keywords should be lowercase phrases.
- If unsure, use null for head_type/tail_type and [] for relations/keywords.
- Output ONLY the JSON, with no explanation.
"""

    def _augment_relations_from_question(self, question: str, rels: List[str]) -> List[str]:
        """
        Heuristically add relation hints from the question text.
        """
        q = question.lower()
        rels_set = set(rels)

        if "mitigat" in q or "reduce" in q or "prevent" in q:
            rels_set.add("MITIGATES")
        if "cause" in q or "driver" in q or "reason" in q:
            rels_set.add("CAUSES")
        if "lead to" in q or "leads to" in q or "result" in q or "impact" in q:
            rels_set.add("LEADS_TO")
        if "require" in q or "must" in q or "oblig" in q or "need to" in q:
            rels_set.add("REQUIRES")

        # keep only valid ones
        return [r for r in rels_set if r in ALLOWED_REL_TYPES]

    def _heuristic_intent(self, question: str) -> GraphIntent:
        """
        Fallback intent if JSON parsing fails completely.
        """
        q = question.lower()
        head_type: Optional[str] = None
        tail_type: Optional[str] = None
        rels: List[str] = []

        if "control" in q or "mitigat" in q:
            head_type = "ControlOrMeasure"
            tail_type = "ThreatOrAttack"
            rels.append("MITIGATES")
        elif "impact" in q or "consequence" in q or "effect" in q:
            head_type = "ThreatOrAttack"
            tail_type = "ImpactOrOutcome"
            rels.append("LEADS_TO")

        rels = self._augment_relations_from_question(question, rels)

        # simple keyword extraction: words >=4 chars
        tokens = re.findall(r"[A-Za-z]{4,}", q)
        stop = {
            "which", "what", "when", "where", "who",
            "help", "helps", "helping",
            "mitigate", "mitigates", "mitigating",
            "small", "business", "businesses",
            "australian", "australia",
            "cyber", "security", "threat", "threats",
            "related", "about", "that", "with", "from",
            "controls", "control",
        }
        keywords = [t for t in tokens if t not in stop]

        # heuristically treat first few as tail keywords
        tail_kws = keywords[:3]
        head_kws: List[str] = []

        return GraphIntent(
            head_type=head_type,
            tail_type=tail_type,
            relations=rels,
            head_keywords=head_kws,
            tail_keywords=tail_kws,
        )

    def _parse_intent_json(self, raw: str, question: str) -> GraphIntent:
        """
        Parse the LLM JSON; if anything goes wrong, fall back to heuristics.
        """
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return self._heuristic_intent(question)

        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return self._heuristic_intent(question)

        head_type = data.get("head_type")
        tail_type = data.get("tail_type")
        if head_type not in ALLOWED_ENTITY_TYPES:
            head_type = None
        if tail_type not in ALLOWED_ENTITY_TYPES:
            tail_type = None

        rels = data.get("relations") or []
        if not isinstance(rels, list):
            rels = []
        rels = [r for r in rels if isinstance(r, str) and r in ALLOWED_REL_TYPES]

        head_kws = data.get("head_keywords") or []
        tail_kws = data.get("tail_keywords") or []
        if not isinstance(head_kws, list):
            head_kws = []
        if not isinstance(tail_kws, list):
            tail_kws = []

        head_kws = [str(k).lower().strip() for k in head_kws if str(k).strip()]
        tail_kws = [str(k).lower().strip() for k in tail_kws if str(k).strip()]

        rels = self._augment_relations_from_question(question, rels)

        return GraphIntent(
            head_type=head_type,
            tail_type=tail_type,
            relations=rels,
            head_keywords=head_kws,
            tail_keywords=tail_kws,
        )

    def extract_intent(self, question: str) -> GraphIntent:
        prompt = self._intent_prompt(question)
        raw = self.llm.generate(prompt, max_new_tokens=128)
        return self._parse_intent_json(raw, question)

    # ---------- FUZZY KEYWORD EXPANSION ----------

    def _entity_names(self) -> List[str]:
        if self._entity_names_cache is None:
            with self.driver.session() as session:
                result = session.run("MATCH (e:Entity) RETURN DISTINCT e.name AS name")
                self._entity_names_cache = [r["name"] for r in result if r["name"]]
        return self._entity_names_cache

    def _fuzzy_expand_keywords(self, keywords: List[str]) -> List[str]:
        """
        Expand each keyword with real entity names that either (a) are a close
        string match (typos/partial words) or (b) are an acronym match — the
        keyword's letters equal a multi-word entity name's initials (e.g. "mfa"
        -> "Multi-Factor Authentication"). The current exact-CONTAINS Cypher
        filter can't catch either case on its own.
        """
        if not keywords:
            return keywords

        names = self._entity_names()
        lower_names = [n.lower() for n in names]
        expanded = set(keywords)

        for kw in keywords:
            kw_l = kw.lower().strip()
            if not kw_l:
                continue
            if kw_l.isalpha() and len(kw_l) >= 2:
                for name_l in lower_names:
                    words = re.findall(r"[a-z0-9]+", name_l)
                    initials = "".join(w[0] for w in words if w)
                    if kw_l == initials:
                        expanded.add(name_l)
            close = difflib.get_close_matches(kw_l, lower_names, n=2, cutoff=0.8)
            expanded.update(close)

        return list(expanded)

    # ---------- 1-HOP KEYWORD EXPANSION ----------

    def _keyword_1hop_facts(self, keywords: List[str], limit: int) -> List[GraphFact]:
        """
        Relaxation tier between the strict/keyword-filtered Cypher and total
        failure: find any entity whose name matches a keyword (regardless of
        type), then pull its 1-hop neighbourhood in either direction. Broader
        recall than the keyword-on-both-ends filter, but still targeted —
        unlike the generic random-sample fallback.
        """
        if not keywords:
            return []

        cypher = """
MATCH (e:Entity)
WHERE ANY(kw IN $keywords WHERE toLower(e.name) CONTAINS toLower(kw))
MATCH (e)-[r:RELATION]-(other:Entity)
WITH startNode(r) AS h, r, endNode(r) AS t
RETURN DISTINCT h.name AS head, r.type AS relation, t.name AS tail
LIMIT $limit
""".strip()
        params = {"keywords": keywords, "limit": limit}
        return self.run_cypher(cypher, params)

    # ---------- CYPHER BUILDING (DETERMINISTIC) ----------

    def build_cypher(self, intent: GraphIntent, limit: int = 25) -> tuple[str, Dict[str, Any]]:
        """
        Build a Cypher query + parameters from a GraphIntent.
        """
        params: Dict[str, Any] = {
            "head_type": intent.head_type,
            "tail_type": intent.tail_type,
            "relations": intent.relations or [],
            "head_keywords": intent.head_keywords or [],
            "tail_keywords": intent.tail_keywords or [],
            "limit": limit,
        }

        cypher = """
MATCH (h:Entity)-[r:RELATION]->(t:Entity)
WHERE ($head_type IS NULL OR h.type = $head_type)
  AND ($tail_type IS NULL OR t.type = $tail_type)
  AND (size($relations) = 0 OR r.type IN $relations)
  AND (
        size($head_keywords) = 0
        OR ANY(kw IN $head_keywords WHERE toLower(h.name) CONTAINS toLower(kw))
      )
  AND (
        size($tail_keywords) = 0
        OR ANY(kw IN $tail_keywords WHERE toLower(t.name) CONTAINS toLower(kw))
      )
RETURN h.name AS head, r.type AS relation, t.name AS tail
LIMIT $limit
""".strip()

        return cypher, params

    # ---------- RUN CYPHER ----------

    def run_cypher(self, cypher: str, params: Dict[str, Any]) -> List[GraphFact]:
        facts: List[GraphFact] = []
        with self.driver.session() as session:
            result = session.run(cypher, **params)
            for record in result:
                head = record.get("head")
                relation = record.get("relation")
                tail = record.get("tail")
                if head and tail:
                    facts.append(
                        GraphFact(
                            head=str(head),
                            relation=str(relation) if relation else "",
                            tail=str(tail),
                        )
                    )
        return facts

    # ---------- ANSWER GENERATION ----------

    def build_answer_prompt(self, question: str, facts: List[GraphFact]) -> str:
        if facts:
            facts_text = "\n".join(
                f"- {f.head} --{f.relation}--> {f.tail}" for f in facts
            )
        else:
            facts_text = "(no relevant facts were retrieved from the knowledge graph)"

        return f"""You are answering a question using ONLY the following facts from a
cybersecurity knowledge graph about Australian small businesses.

FACTS:
{facts_text}

INSTRUCTIONS:
- Use ONLY these facts. Do NOT add any outside knowledge or assumptions.
- If the facts are insufficient, say exactly:
  "I do not have enough information from the knowledge graph to answer this question."
- Write a single concise paragraph (Answer in at most 3 sentences).
- Do NOT include notes, explanations of your reasoning, or self-corrections.
- Do NOT mention chunks, documents, or context.
- Do NOT apologize or self-correct.
- Do NOT repeat the question.
- Do NOT output anything after the answer paragraph.
- Do NOT say "note:", "chunk", "data source", or "let me know".
- Do NOT explain your reasoning.
Your entire reply must be just the final answer.

Question: {question}

Answer (one concise paragraph):
"""

    def answer(
        self,
        question: str,
        max_facts: int = 25,
        fallback: str = "generic",
        expand_1hop: bool = False,
        fuzzy_keywords: bool = False,
    ) -> Dict[str, Any]:
        """
        Full GraphRAG pipeline with deterministic Cypher:
        - LLM: extract intent (types + keywords)
        - Template: build Cypher
        - Neo4j: fetch facts
        - LLM: answer from facts

        fallback: "generic" (random unrelated sample when nothing matches)
        or "honest" (leave facts
        empty so the LLM is instructed to say it lacks evidence, instead of
        answering off an unrelated sample).
        expand_1hop: try a keyword-anchored 1-hop expansion
        before falling back to `fallback`.
        fuzzy_keywords: expand intent keywords with close
        string / acronym matches against real entity names before querying.
        """
        # Step 1: intent
        intent = self.extract_intent(question)
        if fuzzy_keywords:
            intent = GraphIntent(
                head_type=intent.head_type,
                tail_type=intent.tail_type,
                relations=intent.relations,
                head_keywords=self._fuzzy_expand_keywords(intent.head_keywords),
                tail_keywords=self._fuzzy_expand_keywords(intent.tail_keywords),
            )

        # Step 2: build & run Cypher
        cypher, params = self.build_cypher(intent, limit=max_facts)
        facts = self.run_cypher(cypher, params)

        # Step 3: if no facts, relax types/relations (keep keywords)
        if not facts:
            print("[INFO] No facts with intent filter. Falling back to type-agnostic keyword search.")
            relaxed_intent = GraphIntent(
                head_type=None,
                tail_type=None,
                relations=[],
                head_keywords=intent.head_keywords,
                tail_keywords=intent.tail_keywords,
            )
            cypher, params = self.build_cypher(relaxed_intent, limit=max_facts)
            facts = self.run_cypher(cypher, params)

        # Step 3.5: keyword-anchored 1-hop expansion
        if not facts and expand_1hop:
            print("[INFO] No facts after relaxing. Trying keyword-anchored 1-hop expansion.")
            combined_kws = list(set(intent.head_keywords) | set(intent.tail_keywords))
            facts = self._keyword_1hop_facts(combined_kws, limit=max_facts)
            if facts:
                cypher = f"<1-hop expansion around keywords {combined_kws}>"

        # Step 4: still nothing — generic sample or an honest
        # empty-evidence admission
        if not facts and fallback == "generic":
            print("[INFO] No facts found even after relaxing. Using generic graph sample.")
            cypher = """
MATCH (h:Entity)-[r:RELATION]->(t:Entity)
RETURN h.name AS head, r.type AS relation, t.name AS tail
LIMIT $limit
""".strip()
            params = {"limit": max_facts}
            facts = self.run_cypher(cypher, params)
        elif not facts:
            print("[INFO] No facts found even after relaxing. Reporting insufficient evidence (fallback='honest').")

        if len(facts) > max_facts:
            facts = facts[:max_facts]

        # Step 5: answer from facts
        answer_prompt = self.build_answer_prompt(question, facts)
        answer_text = self.llm.generate(answer_prompt, max_new_tokens=128)
        cleaned = clean_answer_text(answer_text, max_sentences=4)

        return {
            "question": question,
            "intent": intent,
            "cypher": cypher,
            "facts": facts,
            "answer": cleaned,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Deterministic GraphRAG demo")
    parser.add_argument(
        "--config",
        type=str,
        default="config/vector_qwen.yaml",
        help="Path to YAML config (must contain llm + graph sections)",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="Which government bodies are responsible for cyber security guidance for Australian SMEs?",
        help="Test question to ask via GraphRAG",
    )

    args = parser.parse_args()

    rag = GraphRAG(args.config)
    result = rag.answer(args.question, max_facts=25)

    print("\n=== GRAPH RAG RESULT ===")
    print("Q:", result["question"])
    print("\nIntent:", result["intent"])
    print("\nCypher used:\n", result["cypher"])
    print("\nFacts used:")
    for f in result["facts"]:
        print(f"  - {f.head} --{f.relation}--> {f.tail}")
    print("\nAnswer:\n", result["answer"])

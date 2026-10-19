from __future__ import annotations

import argparse
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Set

from .config_loader import load_config
from .llm_backend import LLMBackend, LLMConfig
from .ingest import Chunk
from .triple_schema import ALLOWED_ENTITY_TYPES, ALLOWED_REL_TYPES

# ALLOWED_ENTITY_TYPES / ALLOWED_REL_TYPES re-exported from triple_schema (the
# single source of truth for the KG schema).


@dataclass
class KGNode:
    id: str    # internal ID, e.g. "phishing|ThreatOrAttack"
    name: str
    type: str


@dataclass
class KGEdge:
    source_id: str
    target_id: str
    relation: str
    source_doc: str
    chunk_id: str


# --------- Helper: parse JSON from LLM output ---------


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Try to extract the first JSON object from the LLM output.
    Handles cases with ```json ...``` or extra text around it.
    """
    code_block_match = re.search(r"```json(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if code_block_match:
        candidate = code_block_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        candidate = text[start : end + 1]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # The model frequently breaks the overall JSON (stray extra brace,
        # an unescaped quote, running out of the token budget mid-list)
        # while still emitting individually well-formed {"head": ...,
        # "tail": ...} triple objects earlier in the same output. Recover
        # those instead of dropping the whole chunk.
        recovered = []
        for m in re.finditer(r"\{[^{}]*\}", candidate):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                recovered.append(obj)
        return {"triples": recovered} if recovered else None


def _str(v: Any) -> str:
    """Coerce a triple-field value to a stripped string.

    The model usually emits strings but occasionally emits a bare [] for a
    field it has nothing to fill in — treat any non-string as empty rather
    than crashing on .strip().
    """
    return v.strip() if isinstance(v, str) else ""


# --------- Triple extractor ---------
# Extraction-only: emits a raw triples JSON; src.triple_validate gates it
# and src.graph_import_triples is the sole Neo4j-writing path (for both this
# and the curated triples), so the schema gate can't be bypassed by either
# source.


class TripleExtractor:
    def __init__(self, cfg_path: str, corpus_path: Optional[str] = None):
        self.cfg = load_config(cfg_path)

        llm_cfg = LLMConfig(**self.cfg["llm"])
        self.llm = LLMBackend(llm_cfg)

        self.corpus_cache = Path(corpus_path) if corpus_path else Path(self.cfg["data"]["corpus_cache"])
        if not self.corpus_cache.exists():
            raise FileNotFoundError(
                f"Corpus cache not found at {self.corpus_cache}. "
                "Run `python -m src.ingest` first."
            )

        with self.corpus_cache.open("rb") as f:
            self.chunks: List[Chunk] = pickle.load(f)

    # ------------- Triple extraction prompt -------------

    def build_triple_prompt(self, text: str, doc_name: str, chunk_id: str) -> str:
        """
        Prompt for structured triple extraction with a constrained cyber/SMB schema.
        """
        text = text.strip()
        if len(text) > 3000:
            text = text[:3000]

        prompt = f"""You are an information extraction system.

From the following text about cybersecurity and small businesses (Australian context, policies, threats, controls, surveys, reports), extract up to 5 knowledge triples.

Each triple has:
- head: the subject entity
- head_type: one of {sorted(ALLOWED_ENTITY_TYPES)}
- relation: one of {sorted(ALLOWED_REL_TYPES)}
- tail: the object entity
- tail_type: one of {sorted(ALLOWED_ENTITY_TYPES)}

Entity type guidance:
- Organization: businesses, small & medium enterprises, industry bodies, universities, insurers, etc.
- GovernmentBody: government agencies and regulators (e.g. ACSC, ASD, OAIC, AFP, Department of Home Affairs, NIST, NCSC, CCCS, ENISA).
- PolicyOrRegulation: laws, strategies, frameworks, guidelines (e.g. Privacy Act 1988, NIST CSF, Australian Cyber Security Strategy).
- ThreatOrAttack: phishing, ransomware, business email compromise, scams, malware, data breaches, etc.
- Vulnerability: lack of funds, weak passwords, unpatched software, lack of in-house skills, shared accounts, underestimation of cyber risk, etc.
- ControlOrMeasure: multi-factor authentication, backups, training, patching, cyber insurance, policies, checklists, etc.
- AssetOrData: customer data, financial records, IT systems, cloud services, operating systems, personal information, etc.
- ImpactOrOutcome: financial loss, downtime, reputational damage, insolvency, compliance risk, identity theft, etc.
- Other: anything important that does not clearly fit above.

Relation guidance:
- TARGETS: a ThreatOrAttack or actor targets an Organization or AssetOrData.
- MITIGATES: a ControlOrMeasure reduces the likelihood or impact of a ThreatOrAttack, Vulnerability, or ImpactOrOutcome.
- CAUSES: a Vulnerability, constraint, or ThreatOrAttack directly causes a negative ImpactOrOutcome.
- LEADS_TO: an event, condition, or threat leads to an ImpactOrOutcome or consequence.
- REQUIRES: a PolicyOrRegulation or contract requires a ControlOrMeasure, reporting, or other action.
- APPLIES_TO: a PolicyOrRegulation, guideline, or framework applies to a particular Organization, system, or scope.
- RESPONSIBLE_FOR: an Organization or role is responsible for an action, duty, or outcome.
- LOCATED_IN: an Organization or GovernmentBody is located in or scoped to a region (e.g. Australia, the UK, Canada, the EU, the US).
- VULNERABILITY: an Organization or Actor has, exhibits, or is exposed to a Vulnerability- or ThreatOrAttack-typed entity.
- RELATED_TO: a general conceptual connection when none of the above fits.

Rules:
- Use ONLY the allowed entity types and relation types above.
- If you are unsure about an entity type, use "Other".
- If you are unsure about the relation type, use "RELATED_TO".
- Do NOT invent information that is not stated or strongly implied.
- Most chunks of a real policy/guidance document DO contain at least one extractable triple
  (an organization requiring a control, a threat causing an impact, a policy applying to a scope,
  a survey finding about a group of organizations, etc.) — only return an empty list if the text is
  genuinely just a title page, table of contents, references list, or contains no factual claims
  at all. This includes statistical/survey-report text (see EXAMPLE 2) — do not default to an empty
  list just because the text is a statistic rather than a policy statement; use RELATED_TO.
- The output key MUST be exactly "triples" (not "triplets" or any other spelling).

EXAMPLE 1 (for a different document, showing the expected level of extraction):

TEXT: "All staff must complete annual privacy training. Failure to patch known vulnerabilities
has led to a rise in ransomware incidents affecting small organizations."

{{
  "triples": [
    {{"head": "Staff", "head_type": "Organization", "relation": "REQUIRES", "tail": "Annual privacy training", "tail_type": "ControlOrMeasure"}},
    {{"head": "Unpatched known vulnerabilities", "head_type": "Vulnerability", "relation": "LEADS_TO", "tail": "Rise in ransomware incidents", "tail_type": "ImpactOrOutcome"}}
  ]
}}

EXAMPLE 2 (survey/statistical-report text — this style still has extractable triples; use RELATED_TO
when no other relation fits rather than returning an empty list):

TEXT: "55.99% of small enterprises reported making staff aware of their ICT security obligations,
compared to 92.34% of large enterprises."

{{
  "triples": [
    {{"head": "Small enterprises", "head_type": "Organization", "relation": "RELATED_TO", "tail": "Staff awareness of ICT security obligations", "tail_type": "ControlOrMeasure"}}
  ]
}}

Return ONLY valid JSON in the following format (no extra text):

{{
  "triples": [
    {{
      "head": "...",
      "head_type": "...",
      "relation": "...",
      "tail": "...",
      "tail_type": "..."
    }}
  ]
}}

TEXT (from document: {doc_name}, chunk id: {chunk_id}):
{text}
"""
        return prompt

    # ------------- Main extraction function -------------

    def extract(self, chunks: List[Chunk]) -> List[Dict[str, Any]]:
        """
        Iterate over the given chunks, extract triples with the LLM, and
        return them as raw (un-gated) triple dicts ready for src.triple_validate.
        """
        raw_triples: List[Dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            if i % 10 == 0:
                print(f"Processing chunk {i+1}/{len(chunks)} (doc: {chunk.doc_name}, {len(raw_triples)} triples so far)", flush=True)

            prompt = self.build_triple_prompt(chunk.text, chunk.doc_name, chunk.id)
            # config/vector_qwen35.yaml's max_time: 6.0 is tuned for interactive
            # QA latency, not batch extraction — empirically, ~1/4 of extraction
            # generations were hitting that wall mid-JSON (truncated at ~200 of
            # the requested 512 tokens), disproportionately on the dense chunks
            # worth the most triples. Batch extraction isn't latency-sensitive,
            # so give it real room to finish (observed max ~11s to complete).
            raw_output = self.llm.generate(prompt, max_new_tokens=512, max_time=30.0)

            data = extract_json(raw_output)
            if not data:
                continue

            # The extraction model is unreliable about the exact key name
            # (observed: "triples", "triplets", "tripples", "triple_list",
            # "triple" across otherwise-correct outputs) — the wrapper dict
            # always holds exactly one list, so fall back to whichever key
            # holds a list rather than dropping the chunk over a typo.
            triples = data.get("triples")
            if not isinstance(triples, list):
                triples = next((v for v in data.values() if isinstance(v, list)), None)
            if not isinstance(triples, list):
                continue

            for t in triples:
                if not isinstance(t, dict):
                    continue
                t = {k.lower(): v for k, v in t.items()}  # tolerate "Head"/"Tail" casing
                head = _str(t.get("head"))
                tail = _str(t.get("tail"))
                if not head or not tail:
                    continue

                raw_triples.append(
                    {
                        "head": head,
                        "head_type": _str(t.get("head_type")) or "Other",
                        "relation": _str(t.get("relation")),
                        "tail": tail,
                        "tail_type": _str(t.get("tail_type")) or "Other",
                        "source_document": chunk.doc_name,
                        "chunk_id": chunk.id,
                    }
                )

        print(f"Extraction complete. {len(raw_triples)} raw triples from {len(chunks)} chunks.")
        return raw_triples


def docs_new_since(baseline_corpus_path: str, chunks: List[Chunk]) -> Set[str]:
    """doc_names present among `chunks` but absent from the baseline corpus pickle."""
    with open(baseline_corpus_path, "rb") as f:
        baseline_chunks: List[Chunk] = pickle.load(f)
    baseline_docs = {c.doc_name for c in baseline_chunks}
    return {c.doc_name for c in chunks} - baseline_docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vector_qwen35.yaml", help="Path to config YAML (fixes the extraction model)")
    parser.add_argument("--corpus", default=None, help="Override corpus pickle path (defaults to data.corpus_cache in the config)")
    parser.add_argument("--new-since", default=None, help="Path to a baseline corpus pickle; only chunks for docs NOT in it are extracted")
    parser.add_argument("--docs", default=None, help="Comma-separated list of doc_names to restrict to (for targeted re-runs), combined with --new-since if both given")
    parser.add_argument("--max-chunks", type=int, default=None, help="Limit to the first N selected chunks (for smoke tests)")
    parser.add_argument("--out", default="data/triples_raw.json", help="Output path for raw (un-gated) extracted triples")
    parser.add_argument("--append", action="store_true", help="Append to --out (if it exists) instead of overwriting, for targeted re-runs over a subset of docs")
    args = parser.parse_args()

    extractor = TripleExtractor(args.config, corpus_path=args.corpus)
    chunks = extractor.chunks

    if args.new_since:
        doc_names = docs_new_since(args.new_since, chunks)
        print(f"Restricting to {len(doc_names)} docs new since {args.new_since} ({len(doc_names)} docs)")
        chunks = [c for c in chunks if c.doc_name in doc_names]

    if args.docs:
        wanted = {d.strip() for d in args.docs.split(",") if d.strip()}
        print(f"Restricting to {len(wanted)} explicitly named docs")
        chunks = [c for c in chunks if c.doc_name in wanted]

    if args.max_chunks is not None:
        chunks = chunks[: args.max_chunks]

    print(f"Extracting triples from {len(chunks)} chunks using {args.config}")
    raw_triples = extractor.extract(chunks)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.append and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8")).get("triples", [])
        raw_triples = existing + raw_triples
        print(f"Appending to {len(existing)} existing triples in {out_path}")

    out_path.write_text(json.dumps({"triples": raw_triples}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(raw_triples)} raw triples to {out_path}")

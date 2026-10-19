# Hybrid Graph-Vector RAG — Architecture

Full workflow, design rationale, configuration reference, and a complexity/latency analysis for
`src/hybrid_rag.py`'s `HybridRAG`.

![Hybrid Graph-Vector RAG architecture](diagrams/fusion_architecture.png)

Source: `diagrams/fusion_architecture.drawio` (edit in [draw.io](https://app.diagrams.net) or via the
`drawio` CLI — `drawio -x -f svg --theme auto -o diagrams/fusion_architecture.svg
diagrams/fusion_architecture.drawio`, similarly for `png`/`pdf`, after editing the source).

---

## 1. Why a hybrid pipeline at all

Vector RAG and Graph RAG fail differently. Vector RAG retrieves whatever text is *lexically/semantically
closest* to the question, regardless of whether that text actually states the relational fact being
asked about. Graph RAG retrieves *exact structured facts*, but only if the knowledge graph happens to
contain them — and this project found a real coverage gap (the "register gap": list/definitional content
from survey-style documents is underrepresented as KG triples relative to how well vector search handles
the same content). Concatenating both pipelines' outputs naively would just average these failure modes
together. `HybridRAG` instead:

1. Runs both branches, but **couples them** — the vector branch's own retrieval results seed a second,
   targeted graph query, so the graph branch isn't limited to what the question's own keywords happen to
   name.
2. Normalises both branches' outputs into one common, scoreable representation.
3. Fuses them with a principled ranking strategy instead of blind concatenation.
4. Guarantees both branches get a fair hearing in the final context (the quota floor), so one strategy's
   tuning can't silently starve the other.

---

## 2. Workflow

Six stages, matching the diagram top to bottom. Code references are to `src/hybrid_rag.py` unless noted.

### Stage 1 — Query processing: graph intent extraction (LLM call 1/2)

`HybridRAG.answer()` calls `GraphRAG.extract_intent(question)` (reused, unmodified) — one LLM call that
maps the free-text question to a `GraphIntent`: a head/tail entity type, relevant relation types, and
0-3 keywords per side, drawn from the closed 9-entity/11-relation schema (`triple_schema.py`). The
result is then run through `GraphRAG._fuzzy_expand_keywords` (acronym + close-match expansion against
real entity names — e.g. "MFA" → "Multi-Factor Authentication") before being used, since that
improvement is unconditionally beneficial and free to reuse here.

The vector branch needs **no LLM call** at this stage — only an embedding lookup.

### Stage 2 — Dual retrieval

**Vector branch:** `VectorRAG.retrieve(question, top_k=vector_top_k)` — embed the question, top-k
cosine similarity search against the `corpus` Chroma collection. Identical to standalone Vector RAG.

**Graph branch, two prongs, always both run (not "try A, fall back to B"):**

- **(a) Intent-driven deterministic Cypher.** `GraphRAG.build_cypher(intent, limit=graph_max_facts)` +
  `GraphRAG.run_cypher(...)` — the exact same fixed, parameterised template Graph RAG uses standalone.
  No NL-to-Cypher at any point (see §3.3).
- **(b) Entity-anchored 1-hop expansion — the actual hybrid coupling.** `_entity_anchored_facts()`
  takes the vector branch's retrieved chunks, concatenates their text, and checks which of the graph's
  known entity names (≥4 characters, filtering short/common false-positive-prone names) appear as
  substrings in that text. Every matched entity is expanded 1 hop
  (`MATCH (e)-[r:RELATION]-(other) WITH startNode(r) AS h, r, endNode(r) AS t ...`, using
  `startNode`/`endNode` rather than assuming query direction, so the *stored* relation direction is
  never inverted even though the match pattern itself is undirected). This prong can surface facts the
  question's own keywords never would have found directly, but that are genuinely relevant to what the
  question is about — because the vector branch already found text discussing them.

Results from both prongs are deduplicated by `(head, relation, tail)` (prong (a) takes priority on
overlap) into one `graph_facts` list.

### Stage 3 — Common evidence representation (verbalisation)

Both branches are normalised into `EvidenceItem{text, source_doc, origin, raw_score, rank}`:

- **Vector chunks** map directly: `text` = chunk text, `source_doc` = `doc_name`, `origin="vector"`,
  `raw_score` = the Chroma cosine distance, `rank` = retrieval order (1 = best).
- **Graph facts are verbalised into a sentence** — `_verbalize_fact()` looks up the fact's curated
  `supporting_sentence` (a human/NotebookLM-written sentence stored per-triple in the source
  `data/triples.json`, present for the 333 curated triples but not the 774 LLM-extracted ones) and
  uses it verbatim when available; otherwise falls back to a templated `"{head} {relation phrase}
  {tail}."` (`REL_PHRASES` maps each of the 11 relation types to a readable verb phrase, e.g.
  `MITIGATES` → "mitigates", `RESPONSIBLE_FOR` → "is responsible for"). `source_doc` comes from the same
  lookup's `source_document` field, which *is* present for all 1,107 kept triples. `origin="graph"`,
  `raw_score=0.0` (graph has no native continuous relevance score — see the weighted-fusion note in
  §3.2), `rank` = the fact's position after prong (a) then prong (b).

  **Why this reads `data/triples.json` instead of Neo4j:** the graph's `RELATION` edges only ever
  had `type`/`source_doc`/`chunk_id` written onto them (`graph_import_triples.py`) —
  `supporting_sentence` was never persisted to Neo4j. Rather than changing the import schema and
  re-running a clean import for this one field, `HybridRAG` loads the same source JSON once at init into
  an in-memory `(head, relation, tail) → {supporting_sentence, source_document}` lookup. Read-only,
  additive, touches no existing data.

### Stage 4 — Fusion

`self._fuse(question, vector_items, graph_items)` dispatches to one of three strategies (config
`fusion.strategy`, see §4):

- **`rrf`** (default): Reciprocal Rank Fusion, `score(item) = 1 / (rrf_k + rank)`, `rrf_k=60`. Sorts the
  union of both branches by this score. Parameter-free (no weight to tune) and robust to the two
  branches' scores being fundamentally incomparable (Chroma cosine distance vs. Cypher row order) —
  RRF only uses each item's *rank within its own branch*, never a cross-branch score comparison. See §3.2
  for why this is the default.
- **`weighted`**: `score = α·norm(vector_relevance) + (1-α)·norm(graph_relevance)`. Vector's per-item
  score is `1 - distance`, min-max normalised across the current candidate pool. Graph has no native
  score, so its rank stands in (`-rank`, normalised the same way — best rank → highest normalised
  value). The interpretable alternative to RRF — see the fusion ablation in the root README for how its
  `alpha` parameter was swept.
- **`rerank`**: a CPU-resident `cross-encoder/ms-marco-MiniLM-L-6-v2` (lazy-loaded) scores
  `(question, item.text)` for every item in the union and sorts by that score directly.

### Stage 5 — Context construction

`_build_context()` greedily fills a character budget (`fusion.context_char_budget`, see §4.3) from the
fused order, formatting each item as `"- {text} (source: {source_doc})"`. Then the **per-branch quota
floor** (`fusion.min_per_branch`, default 1) runs: if a branch that retrieved ≥1 item ended up with zero
items in the selection, its single best item is forced in — collecting *every* missing branch's
requirement first, then making room for all of them together in one pass (a naive one-branch-at-a-time
implementation can have one branch's floor-enforcement evict the item another branch just forced in;
collecting every branch's requirement up front avoids that). Selected items are split into two labelled
blocks:

```
STRUCTURED FACTS:
- <verbalised graph fact 1>
- <verbalised graph fact 2>
...

SOURCE PASSAGES:
- <vector chunk 1>
- <vector chunk 2>
...
```

### Stage 6 — Generation (LLM call 2/2)

The two blocks are inserted into a prompt structurally identical in spirit to `VectorRAG.build_prompt`
(strict "answer only from the evidence, say so if insufficient" instructions), with the original question
appended, and generated once. **Two LLM calls total per question — the same count as Graph RAG alone.**

---

## 3. Design rationale

### 3.1 Why entity-anchored expansion is *the* hybrid mechanism

A pipeline that just ran Vector RAG and Graph RAG independently and concatenated their outputs would
still be two pipelines, not a hybrid one — neither branch would know the other exists. Seeding the
graph's second retrieval prong with entities found in the vector branch's own top results is what makes
the coupling real: it lets a good vector match pull in graph facts about the *same* entities that the
question's own (often sparse, 0-3 keyword) intent extraction might have missed or under-specified. It
also degrades gracefully — if the vector branch retrieves nothing relevant, the entity-anchored prong
simply finds no matching names and contributes nothing, rather than doing something arbitrary.

### 3.2 Why RRF is the default fusion strategy

The vector and graph branches produce fundamentally incomparable native scores: Chroma's cosine distance
is a continuous, embedding-geometry-dependent number; Cypher has no relevance score at all, only row
order (which itself depends on the traversal order Neo4j happens to return, not a ranked-by-relevance
guarantee). Reciprocal Rank Fusion sidesteps the comparability problem entirely by only using each item's
rank within its own branch — it needs no calibration, no normalisation assumption, and no tuning
parameter beyond `rrf_k` (which mainly controls how much early ranks are favoured over later ones, not a
per-branch weight). `weighted` is offered as the interpretable alternative specifically *because* RRF's
rank-only view can't be explained as "how relevant is this," only "how it ranked" — useful for reporting,
but worth a caveat: `weighted`'s graph-branch scores (rank-based, giving a clean linear spread) can
dominate its vector-branch scores (cosine-distance-based, which sometimes cluster tightly and barely
differentiate after normalisation) — a property of the scoring method worth being aware of, not
something to silently tune away.

### 3.3 Why no NL-to-Cypher

Inherited directly from `graph_rag.py`'s existing, deliberate architectural rule: letting an LLM
generate arbitrary Cypher is a reliability and reproducibility risk — a malformed or semantically-wrong
query fails unpredictably, and results aren't reproducible run to run. `HybridRAG` reuses
`GraphRAG.build_cypher`/`run_cypher` as-is for prong (a), and prong (b)'s entity-anchored expansion is
itself a second **fixed** template (only the `$names` parameter list varies, built in Python from a
simple substring match) — never a model-generated query string. This rule is load-bearing enough that
it constrained the entity-anchored expansion's own design: entity matching happens in Python *before*
the Cypher template is built, exactly mirroring how the fuzzy-keyword expansion widens
`$head_keywords`/`$tail_keywords` without ever touching the query text itself.

### 3.4 Why a per-branch quota floor

Without it, a fusion strategy or a bad `alpha` choice could produce a context built entirely from one
branch — which would make `HybridRAG` degenerate into Vector RAG (or Graph RAG) under the hood while
still being reported as "hybrid," silently invalidating any comparison drawn between the three
strategies. The floor is a structural guarantee (enforced at context-construction time, after fusion,
not by biasing the fusion score itself) that both branches are represented whenever both retrieved
something — separate from the question of which strategy ranks them best.

---

## 4. Configuration reference

Added to every `config/vector_*.yaml`'s `fusion:` block — identical values across all 6 configs, for a
fair cross-model comparison, rather than separate `config/hybrid_*.yaml` files. The same per-model
config file is reused across all three pipeline kinds (see the root README's Configuration section):

| Field | Default | Meaning |
|---|---|---|
| `strategy` | `rrf` | `rrf` \| `weighted` \| `rerank` — which fusion strategy `answer()` uses |
| `rrf_k` | `60` | RRF's rank-damping constant (`rrf` only) |
| `alpha` | `0.5` | Vector-branch weight in `score = α·vector + (1-α)·graph` (`weighted` only) |
| `min_per_branch` | `1` | Per-branch quota floor — minimum items guaranteed from each non-empty branch |
| `context_char_budget` | `12000` | Character budget for the assembled context (see §4.3) |

`HybridRAG.answer()` also takes three call-time parameters (not YAML — these are the same harness-level
retrieval-size parameters exposed as `evaluate_pipelines.py` CLI flags, reused rather than duplicated
into config):

| Parameter | Default | Meaning |
|---|---|---|
| `vector_top_k` | `8` | Vector branch's `top_k` (`evaluate_pipelines.py`'s `VECTOR_TOP_K`) |
| `graph_max_facts` | `25` | Cap on prong (a)'s Cypher `LIMIT` (`GRAPH_MAX_FACTS`) |
| `entity_expansion_limit` | `15` | Cap on prong (b)'s Cypher `LIMIT` — deliberately smaller than `graph_max_facts` since it's the supplementary, not primary, graph prong |

### 4.3 `context_char_budget` derivation

This is deliberately not sized off the largest model's context window. Checked all 6 models' real
windows via `AutoConfig(...).max_position_embeddings` (Ministral-3/Qwen3.5's live under `.text_config`,
being multimodal-shaped configs) rather than assumed:

| Model | Context window (tokens) |
|---|---|
| Mistral 7B v0.3 | **32,768 — smallest, the binding constraint** |
| Qwen3 8B | 40,960 |
| Olmo 3 7B | 65,536 |
| Llama 3.1 8B | 131,072 |
| Ministral 3 8B | 262,144 |
| Qwen3.5 9B | 262,144 |

Budget = `min(12000, (32768 − 1500 reserved) * 4 chars/token) = 12,000` characters — ~30× headroom under
Mistral's real ~124,000-character ceiling (1,500 tokens reserved for the prompt template + question +
generation budget), while still comfortably larger than what a non-hybrid pipeline typically uses
(vector `top_k=8` alone is ≈8,000 characters of chunk text).

---

## 5. Complexity / latency analysis

**LLM calls per question: 2** (intent extraction, final generation) — identical to Graph RAG alone,
despite retrieving from two sources. The vector branch adds no LLM call, only an embedding lookup.

**Neo4j round-trips per question: 2, always exactly 2** (the intent-driven query, the entity-anchored
expansion) — both run unconditionally, once each. This is actually *fewer* round-trips than Graph RAG
can need standalone: `GraphRAG.answer()`'s own staged relaxation (strict filter → relaxed keyword-only
filter → optional 1-hop expansion tier → optional generic-fallback query) can chain up to four sequential
Cypher calls when early attempts return nothing, each one only firing after the previous one came back
empty. `HybridRAG` doesn't need this staging — the vector branch is always available as a floor, so its
two graph prongs run once each and stop.

**Measured latency** (Mistral, 8 questions from `test_qas.csv`, one shared model load, fair
per-question `answer()`-internal timing): Graph RAG averaged 4.27s/question, Hybrid RAG averaged
3.95s/question — **Hybrid was 0.92× Graph RAG's latency, i.e. slightly faster**, not slower, for exactly
the round-trip-count reason above.

**Entity-anchored expansion's Python-side cost:** a substring scan of ~1,774 entity names (current KG
size) against the concatenated text of `vector_top_k` chunks (~8 × ~1000 chars) — a few thousand cheap
string `in` checks, sub-10ms in practice, not a meaningful contributor to total latency.

---

## 6. Evaluation results

The hybrid pipeline was evaluated against Vector RAG and Graph RAG on the full 60-question test set
across all 6 models, plus a fusion ablation answering "is the hybrid genuinely hybrid?".

**Headline finding:** hybrid genuinely fuses (ablations confirm removing either graph-branch component
changes the output), but the effect is model-dependent — it wins outright on quality for `llama` only
(+0.030 METEOR over vector), while its main structural advantage across all 6 models is hallucination
roughly tied with vector (vs. graph alone's 15× higher rate). Full tables and findings:
the [Results section of the root README](../README.md#results).

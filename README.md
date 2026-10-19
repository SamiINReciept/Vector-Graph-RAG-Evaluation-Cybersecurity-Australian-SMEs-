# Vector RAG vs Graph RAG vs Hybrid Fusion RAG for Cybersecurity QA on SMEs

A comparative study of **Vector-based RAG**, **Graph-based RAG**, and a **Hybrid Graph-Vector fusion**
pipeline for answering cybersecurity questions for Small & Medium Enterprises (SMEs). Six open-source
LLMs are benchmarked across all three retrieval strategies — 18 pipelines in total — over a 54-document
corpus of SME cybersecurity guidance from Australia, the US, the UK, Canada, and the EU.

![Quality metrics per model and retrieval strategy](results/figures/fig1_model_strategy_bars.png)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
  - [Vector RAG Pipeline](#vector-rag-pipeline)
  - [Graph RAG Pipeline](#graph-rag-pipeline)
  - [Hybrid Fusion RAG Pipeline](#hybrid-fusion-rag-pipeline)
- [Results](#results)
- [Project Structure](#project-structure)
- [Knowledge Graph Schema](#knowledge-graph-schema)
- [Models Used](#models-used)
- [Evaluation Metrics](#evaluation-metrics)
- [Prerequisites](#prerequisites)
- [Setup & Installation](#setup--installation)
- [Reproduction Guide](#reproduction-guide)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [License](#license)

---

## Overview

This project investigates how three retrieval strategies — dense vector similarity search, structured
knowledge graph traversal, and a hybrid fusion of both — perform for domain-specific question answering
in the SME cybersecurity space.

**Research questions:**
- Does structured graph-based retrieval outperform vector similarity search for domain-specific cybersecurity QA?
- How do different open-source LLMs compare when paired with each retrieval strategy?
- What are the trade-offs in hallucination, completeness, relevance, and latency across Vector, Graph, and Hybrid RAG?
- Does fusing graph facts and vector passages outperform either strategy alone, and if so, on which kinds of questions?

**Corpus:** 54 PDF documents — government cybersecurity guidelines, policy frameworks, surveys, and
threat-landscape reports for small and medium businesses:

| Region | Documents | Examples |
|---|---|---|
| Australia | 33 | ACSC Small Business Cyber Security Guide, Australian Cyber Security Strategy 2023–2030, Information Security Manual, ACSC SME survey |
| United States | 4 | NIST CSF 2.0 Small Business Quick-Start, NIST Small Business Fundamentals, FTC guidance |
| United Kingdom | 4 | NCSC Small Business Guide, Cyber Essentials requirements, DSIT Cyber Security Breaches Survey |
| Canada | 4 | CCCS Baseline Cyber Security Controls for Small and Medium Organizations, CCCS top measures |
| European Union | 5 | ENISA Cybersecurity for SMEs, ENISA 12-step guide, ENISA cloud security guide, Eurostat ICT security |
| International | 4 | OECD D4SME policy highlights, OECD SMEs Going Digital, GCA Small Business Toolkit |

The source PDFs are not redistributed in this repository; the derived knowledge graph and the test set are.

**Test set:** [`data/test_qas.csv`](data/test_qas.csv) — 60 question/answer pairs with gold answers,
split into two slices: `regression` (30 questions over the Australian documents) and `coverage` (30
questions spread across the US, UK, Canadian, EU, and international documents).

---

## Architecture

### Vector RAG Pipeline

```
PDF Documents
     │
     ▼
[Text Extraction] ──► PyMuPDF (fitz)
     │
     ▼
[Chunking] ──► RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
     │
     ▼
[Embedding] ──► BAAI/bge-m3 (SentenceTransformer)
     │
     ▼
[Vector Store] ──► ChromaDB (persistent, on-disk)
     │
     ▼
[Retrieval] ──► Top-k cosine similarity search (k=8)
     │
     ▼
[Generation] ──► LLM generates answer from retrieved chunks
```

### Graph RAG Pipeline

```
PDF Documents
     │
     ├──► [Curated Triples] ──► NotebookLM-assisted, human-reviewed (head, relation, tail) facts
     │
     └──► [LLM Triple Extraction] ──► Structured triples per chunk, constrained to the schema
              │
              ▼
         [Schema Gate] ──► Out-of-schema relations rejected and logged, never silently coerced
              │
              ▼
         [Import] ──► Neo4j Knowledge Graph (1,774 entities / 1,107 relations)
                                    │
                                    ▼
                           [Intent Extraction] ──► LLM maps question to
                                    │               entity types + relations + keywords
                                    ▼
                           [Cypher Template] ──► Deterministic parameterized query
                                    │               (NO natural-language-to-Cypher)
                                    ▼
                           [Neo4j Execution] ──► Retrieved graph facts
                                    │               (relaxation → keyword 1-hop expansion if empty)
                                    ▼
                           [Generation] ──► LLM generates answer from graph facts
```

The Graph RAG pipeline deliberately avoids LLM-generated Cypher. Instead, it uses the LLM only for
**semantic intent extraction** (mapping free-text questions to structured entity types, relation types,
and keywords), then builds Cypher queries from **deterministic templates**. This approach is more
reliable and reproducible than NL-to-Cypher.

### Hybrid Fusion RAG Pipeline

`src/hybrid_rag.py`'s `HybridRAG` composes the two pipelines above rather than duplicating them, sharing
one LLM and one embedding backend. The graph branch is **two-pronged**: the usual intent-driven Cypher
query, plus an **entity-anchored 1-hop expansion** seeded by entity names found in the top vector
chunks — the actual hybrid coupling, not just running both pipelines side by side. Facts and chunks are
normalised into a common evidence representation, fused (Reciprocal Rank Fusion by default; weighted and
cross-encoder reranking are also selectable), and assembled into a labelled, budget-capped context before
a single final generation call — two LLM calls total per question, the same count as Graph RAG alone.

![Hybrid Graph-Vector RAG architecture](docs/diagrams/fusion_architecture.png)

Full workflow, design rationale, configuration reference, and complexity/latency analysis:
[`docs/FUSION_ARCHITECTURE.md`](docs/FUSION_ARCHITECTURE.md).

---

## Results

All 18 pipelines on the 60-question test set. Every number below comes from the CSV files in
[`results/`](results/), which you can open directly in Excel, Google Sheets, or pandas:

| File | Contents |
|---|---|
| `final_metrics.csv` | The headline comparison table below, one row per pipeline |
| `summary_metrics_by_slice.csv` | Same metrics split by `regression` vs. `coverage` slice |
| `summary_metrics_by_region.csv` | Same metrics split by source-document region (AU/US/UK/CA/EU/international) |
| `summary_metrics_by_qtype.csv` | Same metrics split by question type (factual vs. relational; labels in `question_types.csv`) |
| `{pipeline}_raw.csv` | Every question, retrieved context, generated answer, GPU metric, and latency, per pipeline |
| `{pipeline}_with_cpu_metrics.csv` | The same, plus hallucination/completeness/relevance scores |
| `ablation/{variant}/` | The fusion ablation runs (same file layout) |
| `figures/` | The figures referenced below |

### Final metrics

| Model | Strategy | METEOR | BERTScore F1 | Cosine Sim | Completeness | Hallucination | Irrelevance | Latency (s) |
|---|---|---|---|---|---|---|---|---|
| **LLaMA 3.1 8B** | Vector | 0.3380 | 0.8895 | 0.7830 | 0.4684 | 0.0048 | 0.4195 | 2.29 |
| | Graph | 0.1327 | 0.7569 | 0.5874 | 0.2093 | 0.1024 | 0.4713 | 6.53 |
| | Hybrid | 0.3679 | 0.8686 | 0.7954 | 0.5321 | 0.0085 | 0.1875 | 6.71 |
| **Mistral 7B v0.3** | Vector | 0.3619 | 0.9073 | 0.8088 | 0.4215 | 0.0058 | 0.2650 | 1.13 |
| | Graph | 0.2017 | 0.8643 | 0.6806 | 0.2597 | 0.2087 | 0.1126 | 3.79 |
| | Hybrid | 0.3098 | 0.9021 | 0.8001 | 0.3774 | 0.0036 | 0.3619 | 3.59 |
| **Qwen3 8B** | Vector | 0.2811 | 0.8706 | 0.7352 | 0.4024 | 0.0297 | 0.1182 | 3.89 |
| | Graph | 0.1960 | 0.8512 | 0.6748 | 0.3203 | 0.0830 | 0.1062 | 7.04 |
| | Hybrid | 0.2188 | 0.8449 | 0.6629 | 0.3201 | 0.0284 | 0.2471 | 7.61 |
| **Qwen3.5 9B** | Vector | 0.4162 | 0.9030 | 0.8110 | 0.5073 | 0.0040 | 0.1088 | 1.89 |
| | Graph | 0.1770 | 0.8526 | 0.6415 | 0.2611 | 0.1014 | 0.1015 | 4.36 |
| | Hybrid | 0.4227 | 0.9051 | 0.8151 | 0.5132 | 0.0037 | 0.1191 | 4.16 |
| **Ministral 3 8B** | Vector | 0.2944 | 0.9014 | 0.8029 | 0.3854 | 0.0071 | 0.4431 | 1.28 |
| | Graph | 0.1127 | 0.8491 | 0.5633 | 0.1832 | 0.2172 | 0.3883 | 3.36 |
| | Hybrid | 0.2796 | 0.9020 | 0.7999 | 0.3759 | 0.0063 | 0.4473 | 3.32 |
| **Olmo 3 7B** | Vector | 0.2988 | 0.9029 | 0.7923 | 0.3607 | 0.0135 | 0.4672 | 0.91 |
| | Graph | 0.1466 | 0.8530 | 0.5813 | 0.1667 | 0.2887 | 0.4055 | 2.21 |
| | Hybrid | 0.3014 | 0.8993 | 0.7865 | 0.3465 | 0.0118 | 0.4228 | 2.42 |

Higher is better for METEOR, BERTScore F1, Cosine Sim, and Completeness; lower is better for
Hallucination and Irrelevance.

### Key findings

- **Vector RAG is the strongest single strategy for 5 of 6 models.** Only for LLaMA 3.1 does Hybrid win
  outright (+0.030 METEOR over vector). Graph RAG alone is never competitive on quality (bottom 6 of 18
  on METEOR) and carries a real cost: its hallucination rate averages **15× vector/hybrid's** (0.167 vs.
  ~0.011).
- **Qwen3.5 9B is the standout model** — best or near-best on every quality metric at below-average
  latency, regardless of retrieval strategy.
- **Hybrid fusion genuinely combines both retrieval branches, but the effect is model-dependent.** It
  helps 3 of 6 models (LLaMA +0.030, Qwen3.5 +0.007, Olmo 3 +0.003 METEOR) and hurts 3 of 6 (Mistral
  −0.052, Qwen3 −0.062, Ministral 3 −0.015). The ablation below confirms this is a real interaction, not
  model noise.
- **Fusion does not help weaker models more than stronger ones** (the weakest single-strategy model,
  Qwen3, has the largest fusion penalty), and its benefit does **not** concentrate in relational
  questions — hybrid loses more ground to vector RAG on relational questions than on factual ones
  (`summary_metrics_by_qtype.csv`).
- RAGAS-based judge metrics are available (`src/evaluate_ragas_light.py`) but aren't used for these
  numbers — the CPU-based NLI/cross-encoder metrics already cover the same faithfulness/relevance ground
  without a slow LLM-judge pass over all 1,080 question-runs.

### Fusion ablation

Six variants of the hybrid pipeline, run with Mistral 7B as a representative model on the same
60-question test set ([`results/ablation/`](results/ablation/), chart: `results/figures/fig5_ablation.png`):

| Variant | METEOR | Hallucination | Latency (s) |
|---|---|---|---|
| Baseline (RRF fusion, default) | 0.3098 | 0.0036 | 3.59 |
| Rerank fusion | 0.3139 | 0.0109 | 4.74 |
| Weighted fusion, α=0.3 | 0.3061 | 0.0204 | 3.64 |
| Weighted fusion, α=0.5 | 0.3077 | 0.0088 | 3.55 |
| Weighted fusion, α=0.7 | 0.3169 | 0.0097 | 3.60 |
| Graph branch off (vector evidence only) | 0.3458 | 0.0074 | 3.59 |
| Entity-anchored expansion off (Cypher facts only) | 0.3295 | 0.0034 | 3.46 |

For reference: Vector RAG alone scores 0.3619 METEOR with Mistral, Graph RAG alone 0.2017.

- **The fusion strategy barely matters for quality** — RRF, rerank, and weighted (three α settings) all
  land within 0.306–0.317 METEOR. Rerank is the most expensive (+32% latency vs. RRF) for no quality gain
  and the highest hallucination of the group.
- **Removing the graph branch closes most of the gap to vector-only** (0.310 → 0.346, vs. vector alone's
  0.362) — the graph branch has a real, measurable cost for this model, in line with Graph RAG's weak
  standalone score.
- **Keeping only the intent-driven Cypher facts recovers most of that quality** (0.330) while keeping
  hallucination at baseline — the entity-anchored expansion is the bigger drag for this model, while the
  intent-driven graph facts still contribute grounding. Either way, the hybrid coupling measurably changes
  the output rather than adding inert extra text.

### Figures

| File | Shows |
|---|---|
| `fig1_model_strategy_bars.png` | Quality metrics per model, grouped by retrieval strategy |
| `fig2_heatmap.png` | All 18 pipelines × all metrics, as a heatmap |
| `fig3_quality_latency_scatter.png` | Quality vs. latency trade-off across all 18 pipelines |
| `fig4_per_slice.png` | Quality per pipeline, split by `regression` vs. `coverage` slice |
| `fig5_ablation.png` | Hybrid fusion ablation (strategy, alpha, entity expansion, graph branch on/off) |
| `fig6_fusion_kg_overlay.png` | One worked example: how the hybrid pipeline uses vector + graph evidence together, overlaid on the knowledge graph |

![Hybrid fusion on one question, overlaid on the knowledge graph](results/figures/fig6_fusion_kg_overlay.png)

---

## Project Structure

```
├── config/
│   ├── base.yaml                 # Shared defaults (template)
│   ├── vector_llama.yaml         # LLaMA 3.1 8B (used by its vector, graph, and hybrid pipelines)
│   ├── vector_mistral.yaml       # Mistral 7B v0.3
│   ├── vector_qwen.yaml          # Qwen3 8B
│   ├── vector_qwen35.yaml        # Qwen3.5 9B (non-reasoning; needs the transformers 5.x env)
│   ├── vector_ministral3.yaml    # Ministral 3 8B -BF16 (needs the transformers 5.x env)
│   └── vector_olmo3.yaml         # Olmo 3 7B
│
├── data/
│   ├── pdfs/                     # Source PDFs (not included — place your own here)
│   ├── test_qas.csv              # Test set: 60 QA pairs with slice and region labels
│   ├── triples.json              # Schema-gated KG triples imported into Neo4j (1,107)
│   └── kg_nodes.pkl / kg_edges.pkl  # KG pickles used by the visualisation scripts
│
├── src/
│   ├── config_loader.py          # YAML config loading, ${VAR} substitution from .env
│   ├── llm_backend.py            # LLM (HuggingFace) and Embedding (SentenceTransformer) backends
│   ├── ingest.py                 # PDF text extraction and chunking
│   ├── text_utils.py             # Text cleaning for evaluation
│   ├── vector_rag.py             # Vector RAG pipeline (index, retrieve, rerank, generate)
│   ├── triple_schema.py          # Closed entity/relation schema — single source of truth
│   ├── triple_validate.py        # Schema gate: reject (don't flatten) out-of-schema triples
│   ├── graph_build.py            # LLM-based KG triple extraction from chunks → triples JSON
│   ├── graph_import_triples.py   # Import gated triples → Neo4j + kg_nodes/edges pickles
│   ├── graph_rag.py              # Graph RAG pipeline (intent → Cypher → answer)
│   ├── hybrid_rag.py             # Hybrid Graph-Vector fusion pipeline
│   ├── model_smoke_test.py       # Per-model load/generate smoke test (dtype, VRAM, tok/s)
│   ├── eval_metrics.py           # METEOR, BERTScore, cosine similarity
│   ├── evaluate_pipelines.py     # Evaluation harness: model × {vector, graph, hybrid}
│   ├── posthoc_cpu_metrics.py    # CPU post-hoc metrics (hallucination, completeness, relevance)
│   ├── finalized_metrics.py      # Merge GPU + CPU metrics into final_metrics.csv
│   ├── recompute_metrics_from_raw.py  # Recompute summary metrics from existing raw CSVs
│   ├── evaluate_ragas_light.py   # Optional RAGAS-based evaluation (not used for reported numbers)
│   ├── kg_viz.py                 # Interactive KG visualisation (pyvis → HTML)
│   ├── kg_hairball.py            # Static whole-graph + zoomed-subgraph images
│   ├── kg_composite.py           # Composite image (overview + zoom side-by-side)
│   ├── kg_fusion_viz.py          # Query-centric overlay of one hybrid run on the KG
│   └── neo4j_test.py             # Neo4j connectivity test
│
├── results/                      # Final results (see Results above)
│   ├── ablation/                 # Fusion ablation runs
│   └── figures/
│
├── docs/
│   ├── FUSION_ARCHITECTURE.md    # Hybrid pipeline design doc
│   └── diagrams/                 # Architecture diagram (draw.io source + SVG/PNG/PDF)
│
├── .env.example                  # Neo4j credential template
├── requirements.txt              # Dependencies for the main environment
├── requirements-tf5.txt          # Dependencies for the Qwen3.5 / Ministral 3 environment
└── README.md
```

---

## Knowledge Graph Schema

The knowledge graph uses a closed cybersecurity/SME schema, defined once in `src/triple_schema.py`.

### Entity Types

| Entity Type | Description |
|---|---|
| `Organization` | Businesses, SMEs, industry bodies, universities, insurers |
| `GovernmentBody` | Government agencies and regulators (e.g., ACSC, NCSC, CISA, ENISA) |
| `PolicyOrRegulation` | Laws, strategies, frameworks, guidelines (e.g., Privacy Act 1988, NIST CSF) |
| `ThreatOrAttack` | Phishing, ransomware, BEC, scams, malware, data breaches |
| `Vulnerability` | Lack of funds, weak passwords, unpatched software, skill gaps |
| `ControlOrMeasure` | MFA, backups, training, patching, cyber insurance, policies |
| `AssetOrData` | Customer data, financial records, IT systems, cloud services |
| `ImpactOrOutcome` | Financial loss, downtime, reputational damage, insolvency |
| `Other` | Anything that does not clearly fit above |

### Relation Types

| Relation | Meaning |
|---|---|
| `TARGETS` | A threat/attack targets an organization or asset |
| `MITIGATES` | A control/measure reduces likelihood or impact of a threat |
| `CAUSES` | A vulnerability or threat directly causes a negative outcome |
| `LEADS_TO` | An event/condition leads to a consequence |
| `REQUIRES` | A policy/regulation requires a control or action |
| `RECOMMENDS` | An actor advises a control/action without it being mandatory |
| `APPLIES_TO` | A policy/guideline applies to a particular scope |
| `RESPONSIBLE_FOR` | An organization/role is responsible for an action |
| `LOCATED_IN` | An entity is located in or scoped to a region |
| `VULNERABILITY` | An organization/actor has, exhibits, or is exposed to a vulnerability or threat |
| `RELATED_TO` | A general conceptual connection (fallback) |

All nodes are stored with the label `:Entity` and a `type` property; all edges use the label `:RELATION`
with a `type` property. The shipped graph has 1,774 entities and 1,107 relations: 333 curated triples
(each with a supporting sentence and source document) and 774 LLM-extracted triples (Qwen3.5 9B), all
passed through the schema gate.

---

## Models Used

| Component | Model | License | Notes |
|---|---|---|---|
| **LLM 1** | `meta-llama/Llama-3.1-8B-Instruct` | Gated (accept on HF) | 8B instruction-tuned |
| **LLM 2** | `mistralai/Mistral-7B-Instruct-v0.3` | Apache 2.0 | 7B |
| **LLM 3** | `Qwen/Qwen3-8B` | Apache 2.0 | 8B |
| **LLM 4** | `Qwen/Qwen3.5-9B` | Apache 2.0 | 9B, non-reasoning mode (`enable_thinking: false`); needs the transformers 5.x env |
| **LLM 5** | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Apache 2.0 | 8B, BF16 variant (avoids a fragile FP8/triton dependency); needs the transformers 5.x env |
| **LLM 6** | `allenai/Olmo-3-7B-Instruct` | Apache 2.0 | 7B |
| **Embedding** | `BAAI/bge-m3` | MIT | Multilingual embedding via SentenceTransformers |
| **NLI (hallucination)** | `cross-encoder/nli-deberta-v3-small` | Apache 2.0 | NLI-based hallucination/faithfulness scoring |
| **Relevance** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache 2.0 | Relevance scoring; also the optional reranker for Vector/Hybrid RAG |

All LLMs are loaded via HuggingFace Transformers in `bfloat16` with `device_map="auto"`. Generation
guardrails include `max_time` (6s for QA, 30s for KG extraction), `no_repeat_ngram_size=6`, and
`repetition_penalty≈1.1`, to stop small models from rambling or looping.

---

## Evaluation Metrics

### GPU metrics (`eval_metrics.py`, computed inline by the harness)

| Metric | Description |
|---|---|
| **METEOR** | Token-level overlap with stemming, synonyms, and word order |
| **BERTScore F1** | Contextual embedding similarity between generated and reference answers |
| **Cosine Similarity** | Embedding similarity using BAAI/bge-m3 |

### CPU post-hoc metrics (`posthoc_cpu_metrics.py`)

| Metric | Description | Direction |
|---|---|---|
| **Completeness** | ROUGE-L recall of gold answer content in the generated answer | Higher = better |
| **Hallucination** | NLI contradiction probability (context as premise, answer as hypothesis) | Lower = better |
| **Irrelevance** | 1 − answer relevance score (cross-encoder query–answer similarity) | Lower = better |
| **Faithfulness** | NLI entailment probability (answer grounded in retrieved context) | Higher = better |
| **Context Relevance** | Cross-encoder relevance of retrieved context to the query | Higher = better |

Heavier metrics are deliberately separate post-hoc passes over the `*_raw.csv` files, so they can be
re-run without re-invoking the LLMs.

---

## Prerequisites

- **Python** 3.11
- **GPU**: CUDA GPU with ≥16 GB VRAM (7–9B models in bfloat16)
- **Neo4j** 5.x — local install, Docker, or [Neo4j Aura](https://neo4j.com/cloud/aura/) free tier — for Graph and Hybrid RAG
- **HuggingFace** access token, with Meta's license accepted for [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) (the only gated model)
- **Disk**: ~60 GB for all six models' weights (downloaded on first use)

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/SamiINReciept/Vector-Graph-Hybrid-RAG-Cybersecurity-SMEs.git
cd Vector-Graph-Hybrid-RAG-Cybersecurity-SMEs
```

### 2. Create the environment(s)

Four of the six models (LLaMA 3.1, Mistral, Qwen3, Olmo 3) share one environment. Qwen3.5 and
Ministral 3 need `transformers` 5.x, which conflicts with the 4.x the other four are pinned to, so they
use a second environment. You only need it if you plan to run those two models.

```bash
conda create -n rag python=3.11 -y
conda activate rag
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Optional, only for Qwen3.5 / Ministral 3:
conda create -n rag-tf5 python=3.11 -y
conda activate rag-tf5
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-tf5.txt
```

### 3. Download NLTK data (for METEOR)

```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 4. Set up Neo4j

Any Neo4j instance reachable at a `bolt://` URI works. With Docker:

```bash
docker run -d --name neo4j-rag -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/<your-password> neo4j:5
```

Without Docker, download a JDK 17+ and the [Neo4j Community Server](https://neo4j.com/deployment-center/)
tarball, then:

```bash
export JAVA_HOME=/path/to/jdk
cd /path/to/neo4j-community-*
./bin/neo4j-admin dbms set-initial-password '<your-password>'
./bin/neo4j start          # bolt://localhost:7687, browser at http://localhost:7474
```

### 5. Configure credentials

```bash
cp .env.example .env
# edit .env:
# NEO4J_URI=bolt://localhost:7687
# NEO4J_USER=neo4j
# NEO4J_PASSWORD=<your-password>
```

`config_loader.py` substitutes `${NEO4J_URI}` / `${NEO4J_USER}` / `${NEO4J_PASSWORD}` in the config files
from `.env`, so credentials never live in a YAML file. Check the connection with:

```bash
python -m src.neo4j_test
```

### 6. Log in to HuggingFace

```bash
huggingface-cli login
```

### 7. Add the source PDFs

Place the PDF documents in `data/pdfs/`.

---

## Reproduction Guide

### Step 1: Ingest PDFs into chunks

```bash
python -m src.ingest            # data/pdfs/*.pdf -> data/corpus.pkl (1000-char chunks, 150 overlap)
```

### Step 2: Build the vector index

```bash
python -m src.vector_rag --config config/vector_mistral.yaml
```

Embeds every chunk of `data/corpus.pkl` with BAAI/bge-m3 into the ChromaDB collection `corpus` under
`data/vector_store/`. All configs share this collection; if it already has records, the rebuild is skipped.

### Step 3: Build the knowledge graph

**Option A — import the shipped triples (recommended):**

```bash
python -m src.graph_import_triples --clean      # data/triples.json -> Neo4j + data/kg_*.pkl
```

**Option B — extract fresh triples with an LLM**, gate them, and import the kept set:

```bash
python -m src.graph_build --config config/vector_qwen35.yaml --out data/triples_raw.json
python -m src.triple_validate --in data/triples_raw.json \
  --kept-out data/triples_kept.json --rejected-out data/triples_rejected.json
python -m src.graph_import_triples --triples data/triples_kept.json --clean
```

Every triple passes through the schema gate (`triple_validate`), which rejects out-of-schema relations
with a logged reason instead of silently coercing them to `RELATED_TO`.

### Step 4: Run the evaluation pipelines

```bash
python -m src.evaluate_pipelines --results-dir results/my_run
```

Runs all 18 pipelines over `data/test_qas.csv`: retrieval → generation → answer cleaning → METEOR,
BERTScore F1, and cosine similarity (overall and per slice). Writes `{pipeline}_raw.csv`,
`summary_metrics.csv`, and `summary_metrics_by_slice.csv` into the results directory.

- `--models llama qwen35 ...` / `--kinds vector graph hybrid` run a subset — e.g. run Qwen3.5 and
  Ministral 3 from the `rag-tf5` environment and the other four from `rag`, into the same results
  directory (summary rows are merged, not overwritten).
- `--top-k`, `--max-facts`, `--vector-rerank`, `--graph-fallback`, `--graph-expand-1hop`,
  `--graph-fuzzy-keywords`, `--fusion-strategy`, `--fusion-alpha`, `--entity-expansion-limit` override
  the retrieval/fusion defaults (`--help` for details).
- Omitting `--results-dir` writes into `results/` and overwrites the published results.

### Step 5: Compute post-hoc CPU metrics

```bash
python -m src.posthoc_cpu_metrics --results-dir results/my_run
```

Adds NLI hallucination/faithfulness, cross-encoder relevance, and ROUGE-L completeness to every
`{pipeline}_raw.csv`, writing `{pipeline}_with_cpu_metrics.csv` and `summary_cpu_metrics.csv`.

### Step 6: Produce final metrics

```bash
python -m src.finalized_metrics --results-dir results/my_run
```

Merges GPU and CPU metrics into `final_metrics.csv`.

### Step 7: Visualise the knowledge graph

These read `data/kg_nodes.pkl` / `data/kg_edges.pkl` (no Neo4j or GPU needed), except the fusion overlay.

```bash
python -m src.kg_viz          # graph.html — interactive, all 1,774 nodes, coloured by type and region
python -m src.kg_hairball     # kg_hairball.jpg (whole-graph overview) + kg_zoom.jpg (top hub, 1-hop)
python -m src.kg_composite    # kg_composite.jpg — overview and zoom side-by-side (run after kg_hairball)
```

The query-centric fusion overlay runs one question through `HybridRAG` for real (needs Neo4j, the
Chroma store, and a GPU) and draws which entities the vector branch anchored, which graph facts were
retrieved by intent vs. entity-anchored expansion, which survived fusion, and which documents they came
from:

```bash
python -m src.kg_fusion_viz                        # -> results/figures/fig6_fusion_kg_overlay.png (+ .trace.json)
python -m src.kg_fusion_viz --config config/vector_qwen35.yaml --question "..." --out my_figure.png
```

---

## Configuration

Each pipeline is driven by a YAML file in `config/`:

| Section | Parameters |
|---|---|
| `data` | PDF directory, corpus cache path |
| `chunking` | `chunk_size` (1000), `chunk_overlap` (150) |
| `embedding` | Model name (`BAAI/bge-m3`), batch size, device |
| `llm` | Model name, dtype, `max_new_tokens`, `temperature`, `top_p`, guardrails (`max_time`, `no_repeat_ngram_size`, `repetition_penalty`), chat-template switches (`use_chat_template`, `enable_thinking`) |
| `vector_store` | ChromaDB persist directory and collection name |
| `graph` | Neo4j URI, user, password — as `${VAR}` placeholders resolved from `.env` |
| `fusion` | Hybrid only: `strategy` (`rrf` / `weighted` / `rerank`), `rrf_k`, `alpha`, `min_per_branch`, `context_char_budget` |

Each `config/vector_*.yaml` is complete and standalone (`base.yaml` is a template, not inherited). **The
same per-model config serves all three pipeline kinds** — `vector_llama`, `graph_llama`, and
`hybrid_llama` all load `config/vector_llama.yaml`; the retrieval strategy is selected by
`evaluate_pipelines.py`'s `PIPELINES` list, not by the config.

### Running a single pipeline

```bash
python -m src.vector_rag --config config/vector_llama.yaml --question "What is multi-factor authentication?"
python -m src.graph_rag  --config config/vector_mistral.yaml --question "What impacts do ransomware incidents have on small businesses?"
python -m src.hybrid_rag --config config/vector_mistral.yaml --question "Which cyber security controls help small businesses mitigate phishing attacks?"
```

`hybrid_rag` also prints the fused evidence (origin, rank, score) used for the final answer.

---

## Limitations

- **Inference is plain HuggingFace `transformers`**, one question at a time with no batching — a full
  18-pipeline sweep is slow. A batched server such as vLLM would speed it up substantially.
- **Some KG triples have head and tail reversed** (~14 confirmed, ~9 ambiguous of 1,107) — a
  semantic-direction error the schema gate cannot detect, since the relation type itself is valid.
- **Single test set of 60 questions** with reference answers; differences of a few hundredths of METEOR
  between pipelines should be read with that sample size in mind.

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).

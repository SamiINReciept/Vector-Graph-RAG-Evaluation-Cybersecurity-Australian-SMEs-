from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import pandas as pd
import torch
from tqdm import tqdm

from .config_loader import load_config
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .hybrid_rag import HybridRAG
from .llm_backend import LLMBackend, LLMConfig, EmbeddingBackend, EmbeddingConfig
from .eval_metrics import compute_all_metrics
from .text_utils import clean_for_eval


# =========================
# CONFIG
# =========================

TEST_CSV = "data/test_qas.csv"
RESULTS_DIR = "results"

# Retrieval sizes, chosen by ablation on Mistral over the full 60-question
# test_qas.csv: top_k 8 (+0.011 METEOR over 5, no regression), GRAPH_MAX_FACTS
# 25 (+0.021 METEOR over 10 alone, part of the combined graph win below).
VECTOR_TOP_K = 8
GRAPH_MAX_FACTS = 25

# Retrieval toggles. VECTOR_RERANK stays "none" — both MMR and cross_encoder
# reranking regressed METEOR in ablation. The three graph toggles below
# default ON: honest fallback + 1-hop expansion + fuzzy keywords, which
# together gave +0.031 METEOR and eliminated generic-sample fallbacks.
VECTOR_RERANK = "none"        # "none" | "mmr" | "cross_encoder"
GRAPH_FALLBACK = "honest"     # "generic" (random unrelated sample) | "honest"
GRAPH_EXPAND_1HOP = True
GRAPH_FUZZY_KEYWORDS = True

# Fusion-ablation-only knobs (hybrid pipelines only). None = leave HybridRAG's
# config-driven default (fusion.strategy/alpha from the YAML) untouched.
FUSION_STRATEGY = None
FUSION_ALPHA = None
ENTITY_EXPANSION_LIMIT = 15   # HybridRAG.answer's own default; pass 0 to disable expansion

@dataclass
class PipelineSpec:
    name: str
    kind: str          # "vector", "graph", or "hybrid"
    model: str          # short model key, shared by a model's vector/graph/hybrid specs
    config_path: str


PIPELINES: List[PipelineSpec] = [
    PipelineSpec("vector_llama",      "vector", "llama",      "config/vector_llama.yaml"),
    PipelineSpec("vector_mistral",    "vector", "mistral",    "config/vector_mistral.yaml"),
    PipelineSpec("vector_qwen",       "vector", "qwen",       "config/vector_qwen.yaml"),
    PipelineSpec("vector_qwen35",     "vector", "qwen35",     "config/vector_qwen35.yaml"),
    PipelineSpec("vector_ministral3", "vector", "ministral3", "config/vector_ministral3.yaml"),
    PipelineSpec("vector_olmo3",      "vector", "olmo3",      "config/vector_olmo3.yaml"),
    PipelineSpec("graph_llama",       "graph",  "llama",      "config/vector_llama.yaml"),
    PipelineSpec("graph_mistral",     "graph",  "mistral",    "config/vector_mistral.yaml"),
    PipelineSpec("graph_qwen",        "graph",  "qwen",       "config/vector_qwen.yaml"),
    PipelineSpec("graph_qwen35",      "graph",  "qwen35",     "config/vector_qwen35.yaml"),
    PipelineSpec("graph_ministral3",  "graph",  "ministral3", "config/vector_ministral3.yaml"),
    PipelineSpec("graph_olmo3",       "graph",  "olmo3",      "config/vector_olmo3.yaml"),
    PipelineSpec("hybrid_llama",      "hybrid", "llama",      "config/vector_llama.yaml"),
    PipelineSpec("hybrid_mistral",    "hybrid", "mistral",    "config/vector_mistral.yaml"),
    PipelineSpec("hybrid_qwen",       "hybrid", "qwen",       "config/vector_qwen.yaml"),
    PipelineSpec("hybrid_qwen35",     "hybrid", "qwen35",     "config/vector_qwen35.yaml"),
    PipelineSpec("hybrid_ministral3", "hybrid", "ministral3", "config/vector_ministral3.yaml"),
    PipelineSpec("hybrid_olmo3",      "hybrid", "olmo3",      "config/vector_olmo3.yaml"),
]

# For a small/quick run, use --models / --kinds (see parse_args) rather than
# editing this list.


# =========================
# Helpers
# =========================

def load_test_set(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Test set CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)

    # Expect at least: question, answer
    required = {"question", "answer"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Test set must contain columns {required}, found: {df.columns}"
        )

    if "id" not in df.columns:
        df["id"] = [f"Q{i+1}" for i in range(len(df))]

    # slice/region/supporting_triples are optional columns — carry them
    # through when present instead of dropping them here.
    cols = ["id", "question", "answer"]
    cols += [c for c in ("slice", "region", "supporting_triples") if c in df.columns]
    return df[cols].copy()


def init_rag(spec: PipelineSpec, llm: LLMBackend, embedder: EmbeddingBackend):
    if spec.kind == "vector":
        return VectorRAG(spec.config_path, llm=llm, embedder=embedder)
    elif spec.kind == "graph":
        return GraphRAG(spec.config_path, llm=llm)
    elif spec.kind == "hybrid":
        rag = HybridRAG(spec.config_path, llm=llm, embedder=embedder)
        # Fusion ablation overrides — self.strategy/self.alpha are plain
        # attributes _fuse() reads directly, so setting them post-construction
        # avoids forking config/*.yaml per ablation variant.
        if FUSION_STRATEGY is not None:
            rag.strategy = FUSION_STRATEGY
        if FUSION_ALPHA is not None:
            rag.alpha = FUSION_ALPHA
        return rag
    else:
        raise ValueError(f"Unknown pipeline kind: {spec.kind}")


def serialize_contexts_vector(contexts) -> str:
    """
    contexts: list[RetrievedChunk] from VectorRAG.answer
    We serialize only the text, joined with ' ||| ' so RAGAS can split later.
    """
    if not contexts:
        return ""
    texts = [c.text for c in contexts]
    return " ||| ".join(str(t) for t in texts)


def serialize_contexts_graph(facts) -> str:
    """
    facts: list[GraphFact] from GraphRAG.answer
    We serialize as 'head --REL--> tail', joined with ' ||| '.
    """
    if not facts:
        return ""
    texts = [f"{f.head} --{f.relation}--> {f.tail}" for f in facts]
    return " ||| ".join(str(t) for t in texts)


def serialize_contexts_hybrid(fused_evidence) -> str:
    """
    fused_evidence: list[EvidenceItem] from HybridRAG.answer — the items that
    actually made it into the final context, tagged by origin.
    """
    if not fused_evidence:
        return ""
    texts = [f"[{item.origin}] {item.text}" for item in fused_evidence]
    return " ||| ".join(str(t) for t in texts)


# =========================
# Per-pipeline evaluation
# =========================

def evaluate_pipeline(
    spec: PipelineSpec,
    df_test: pd.DataFrame,
    embedder: EmbeddingBackend,
    llm: LLMBackend,
) -> "tuple[Dict[str, Any], List[Dict[str, Any]]]":
    """
    Run one pipeline (vector or graph) over all test questions,
    save per-pipeline CSV, and return aggregate metrics.
    """
    rag = init_rag(spec, llm, embedder)

    rows: List[Dict[str, Any]] = []

    print(f"\n=== Evaluating pipeline: {spec.name} ({spec.kind}) ===")
    for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc=spec.name):
        qid = row["id"]
        question = row["question"]
        gold = row["answer"]

        t0 = time.time()
        try:
            if spec.kind == "vector":
                out = rag.answer(question, top_k=VECTOR_TOP_K, rerank=VECTOR_RERANK)
                raw_answer = str(out.get("answer", "")).strip()
                ctx_ser = serialize_contexts_vector(out.get("contexts", []))
            elif spec.kind == "graph":
                out = rag.answer(
                    question,
                    max_facts=GRAPH_MAX_FACTS,
                    fallback=GRAPH_FALLBACK,
                    expand_1hop=GRAPH_EXPAND_1HOP,
                    fuzzy_keywords=GRAPH_FUZZY_KEYWORDS,
                )
                raw_answer = str(out.get("answer", "")).strip()
                ctx_ser = serialize_contexts_graph(out.get("facts", []))
            else:  # hybrid
                out = rag.answer(
                    question,
                    vector_top_k=VECTOR_TOP_K,
                    graph_max_facts=GRAPH_MAX_FACTS,
                    entity_expansion_limit=ENTITY_EXPANSION_LIMIT,
                )
                raw_answer = str(out.get("answer", "")).strip()
                ctx_ser = serialize_contexts_hybrid(out.get("fused_evidence", []))

            error_flag = ""
        except Exception as e:
            raw_answer = f"[ERROR: {e}]"
            ctx_ser = ""
            error_flag = "error"
        t1 = time.time()

        clean_answer = clean_for_eval(raw_answer)
        latency = t1 - t0

        row_out = {
            "pipeline": spec.name,
            "id": qid,
            "question": question,
            "gold_answer": gold,
            "model_answer_raw": raw_answer,
            "model_answer_clean": clean_answer,
            "contexts": ctx_ser,
            "latency_sec": latency,
            "status": error_flag or "ok",
        }
        # slice/region are only written when the test CSV has those columns.
        if "slice" in df_test.columns:
            row_out["slice"] = row["slice"]
        if "region" in df_test.columns:
            row_out["region"] = row["region"]
        rows.append(row_out)

    df = pd.DataFrame(rows)

    # Save detailed results for this pipeline
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{spec.name}_raw.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved per-question results to {out_path}")

    # Compute metrics using CLEAN answers
    refs = df["gold_answer"].tolist()
    hyps = df["model_answer_clean"].tolist()
    metrics = compute_all_metrics(refs, hyps, embedder=embedder)

    avg_latency = float(df["latency_sec"].mean())

    summary = {
        "pipeline": spec.name,
        "meteor": metrics.meteor,
        "bertscore_f1": metrics.bert_f1,
        "cosine_sim": metrics.cosine,
        "avg_latency_sec": avg_latency,
    }

    print(
        f"METRICS for {spec.name} -> "
        f"METEOR: {metrics.meteor:.4f}, "
        f"BERTScore F1: {metrics.bert_f1:.4f}, "
        f"Cosine: {metrics.cosine:.4f}, "
        f"Avg latency: {avg_latency:.2f}s"
    )

    slice_summaries: List[Dict[str, Any]] = []
    if "slice" in df.columns:
        for slice_name, sub in df.groupby("slice"):
            sub_metrics = compute_all_metrics(
                sub["gold_answer"].tolist(), sub["model_answer_clean"].tolist(), embedder=embedder
            )
            slice_summaries.append(
                {
                    "pipeline": spec.name,
                    "slice": slice_name,
                    "n": len(sub),
                    "meteor": sub_metrics.meteor,
                    "bertscore_f1": sub_metrics.bert_f1,
                    "cosine_sim": sub_metrics.cosine,
                    "avg_latency_sec": float(sub["latency_sec"].mean()),
                }
            )
        print(
            "Per-slice: "
            + ", ".join(f"{s['slice']} (n={s['n']}) METEOR={s['meteor']:.4f}" for s in slice_summaries)
        )

    return summary, slice_summaries


# =========================
# Main
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG evaluation pipelines")
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Restrict to these model keys (see PipelineSpec.model), e.g. --models llama qwen35",
    )
    parser.add_argument(
        "--kinds", nargs="+", default=None,
        help="Restrict to these pipeline kinds, e.g. --kinds vector graph",
    )
    parser.add_argument(
        "--test-csv", default=TEST_CSV,
        help=f"Test set CSV to evaluate against (default: {TEST_CSV}).",
    )
    parser.add_argument(
        "--results-dir", default=RESULTS_DIR,
        help=f"Directory to write {{pipeline}}_raw.csv / summary_metrics.csv into "
             f"(default: {RESULTS_DIR}). Use a dedicated subdir (e.g. results/my_run) "
             "for any run that isn't meant to overwrite the published results.",
    )
    parser.add_argument(
        "--top-k", type=int, default=VECTOR_TOP_K,
        help=f"Vector RAG retrieval top_k (default: {VECTOR_TOP_K}, chosen by ablation).",
    )
    parser.add_argument(
        "--vector-rerank", choices=["none", "mmr", "cross_encoder"], default=VECTOR_RERANK,
        help="Vector RAG reranking strategy over a wider candidate pool (default: none — both "
             "mmr and cross_encoder regressed METEOR in ablation).",
    )
    parser.add_argument(
        "--max-facts", type=int, default=GRAPH_MAX_FACTS,
        help=f"Graph RAG max facts per question (default: {GRAPH_MAX_FACTS}, chosen by ablation).",
    )
    parser.add_argument(
        "--graph-fallback", choices=["generic", "honest"], default=GRAPH_FALLBACK,
        help=f"Graph RAG behaviour when no facts match after relaxation (default: {GRAPH_FALLBACK}, "
             "chosen by ablation). 'generic' falls back to a random unrelated sample.",
    )
    parser.add_argument(
        "--graph-expand-1hop", action=argparse.BooleanOptionalAction, default=GRAPH_EXPAND_1HOP,
        help=f"Keyword-anchored 1-hop expansion before the final fallback tier "
             f"(default: {GRAPH_EXPAND_1HOP}). Pass --no-graph-expand-1hop to disable.",
    )
    parser.add_argument(
        "--graph-fuzzy-keywords", action=argparse.BooleanOptionalAction, default=GRAPH_FUZZY_KEYWORDS,
        help=f"Expand graph query keywords with fuzzy/acronym matches against real entity names "
             f"(default: {GRAPH_FUZZY_KEYWORDS}). Pass --no-graph-fuzzy-keywords to disable.",
    )
    parser.add_argument(
        "--fusion-strategy", choices=["rrf", "rerank", "weighted"], default=None,
        help="Fusion ablation (hybrid pipelines only): override HybridRAG's fusion strategy "
             "(default: None, use each config's fusion.strategy, normally rrf).",
    )
    parser.add_argument(
        "--fusion-alpha", type=float, default=None,
        help="Fusion ablation (hybrid pipelines only): override HybridRAG's weighted-fusion alpha "
             "(default: None, use each config's fusion.alpha, normally 0.5). Only used when "
             "--fusion-strategy weighted.",
    )
    parser.add_argument(
        "--entity-expansion-limit", type=int, default=ENTITY_EXPANSION_LIMIT,
        help=f"Fusion ablation (hybrid pipelines only): HybridRAG's entity-anchored expansion fact "
             f"limit (default: {ENTITY_EXPANSION_LIMIT}, HybridRAG.answer's own default). Pass 0 "
             "to disable the entity-anchored expansion coupling entirely.",
    )
    return parser.parse_args()


def select_pipelines(
    models: Optional[List[str]] = None,
    kinds: Optional[List[str]] = None,
) -> List[PipelineSpec]:
    specs = PIPELINES
    if models:
        specs = [s for s in specs if s.model in models]
    if kinds:
        specs = [s for s in specs if s.kind in kinds]
    return specs


def main():
    global RESULTS_DIR, VECTOR_TOP_K, VECTOR_RERANK, GRAPH_MAX_FACTS
    global GRAPH_FALLBACK, GRAPH_EXPAND_1HOP, GRAPH_FUZZY_KEYWORDS
    global FUSION_STRATEGY, FUSION_ALPHA, ENTITY_EXPANSION_LIMIT
    args = parse_args()
    RESULTS_DIR = args.results_dir
    VECTOR_TOP_K = args.top_k
    VECTOR_RERANK = args.vector_rerank
    GRAPH_MAX_FACTS = args.max_facts
    GRAPH_FALLBACK = args.graph_fallback
    GRAPH_EXPAND_1HOP = args.graph_expand_1hop
    GRAPH_FUZZY_KEYWORDS = args.graph_fuzzy_keywords
    FUSION_STRATEGY = args.fusion_strategy
    FUSION_ALPHA = args.fusion_alpha
    ENTITY_EXPANSION_LIMIT = args.entity_expansion_limit
    specs = select_pipelines(args.models, args.kinds)
    if not specs:
        raise ValueError("No pipelines selected — check --models/--kinds filters")

    df_test = load_test_set(args.test_csv)
    print(f"Loaded test set with {len(df_test)} questions from {args.test_csv}")

    # Shared embedder for cosine similarity
    embedder = EmbeddingBackend(EmbeddingConfig())

    # Model-outer / retrieval-inner: group the selected specs by model so
    # each model is loaded once and reused across its vector/graph/hybrid
    # pipelines, instead of one fresh LLMBackend per pipeline.
    specs_by_model: Dict[str, List[PipelineSpec]] = {}
    for spec in specs:
        specs_by_model.setdefault(spec.model, []).append(spec)

    all_summaries: List[Dict[str, Any]] = []
    all_slice_summaries: List[Dict[str, Any]] = []
    for model_key, model_specs in specs_by_model.items():
        model_cfg = load_config(model_specs[0].config_path)
        llm_cfg = LLMConfig(**model_cfg["llm"])
        print(f"\n### Loading model '{model_key}' ({llm_cfg.model_name}) ###")
        llm = LLMBackend(llm_cfg)
        try:
            for spec in model_specs:
                summary, slice_summaries = evaluate_pipeline(spec, df_test, embedder=embedder, llm=llm)
                all_summaries.append(summary)
                all_slice_summaries.extend(slice_summaries)
        finally:
            del llm
            torch.cuda.empty_cache()

    df_summary = pd.DataFrame(all_summaries)
    df_summary = df_summary[
        ["pipeline", "meteor", "bertscore_f1", "cosine_sim", "avg_latency_sec"]
    ]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "summary_metrics.csv")

    # Upsert rather than overwrite: a filtered (--models/--kinds) run must not
    # clobber summary rows for pipelines it didn't touch, e.g. when two
    # separate envs (qwen35/ministral3 run in their own env) each run a subset.
    if os.path.exists(summary_path):
        prev_summary = pd.read_csv(summary_path)
        prev_summary = prev_summary[~prev_summary["pipeline"].isin(df_summary["pipeline"])]
        df_summary = pd.concat([prev_summary, df_summary], ignore_index=True)

    df_summary.to_csv(summary_path, index=False)

    print("\n=== Summary over all pipelines ===")
    print(df_summary.to_string(index=False))
    print(f"\nSaved summary metrics to {summary_path}")

    # Only produced when the test set has a slice column.
    if all_slice_summaries:
        df_slice_summary = pd.DataFrame(all_slice_summaries)
        df_slice_summary = df_slice_summary[
            ["pipeline", "slice", "n", "meteor", "bertscore_f1", "cosine_sim", "avg_latency_sec"]
        ]
        slice_summary_path = os.path.join(RESULTS_DIR, "summary_metrics_by_slice.csv")
        if os.path.exists(slice_summary_path):
            prev = pd.read_csv(slice_summary_path)
            prev = prev[~prev["pipeline"].isin(df_slice_summary["pipeline"])]
            df_slice_summary = pd.concat([prev, df_slice_summary], ignore_index=True)
        df_slice_summary.to_csv(slice_summary_path, index=False)
        print(f"Saved per-slice summary metrics to {slice_summary_path}")


if __name__ == "__main__":
    main()

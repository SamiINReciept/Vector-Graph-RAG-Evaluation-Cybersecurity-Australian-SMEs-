from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
)
from ragas.run_config import RunConfig

from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


# =========================
# CONFIG
# =========================

RESULTS_DIR = "results"

# How many Qs per pipeline to use for RAGAS (local-judge RAGAS is slow — each
# metric issues several LLM calls per sample). Lower this to save time.
N_QUESTIONS = 30

@dataclass
class PipelineSpec:
    name: str
    csv_path: str


def discover_pipelines(results_dir: str) -> List[PipelineSpec]:
    """
    Build PIPELINES from whatever {name}_raw.csv files evaluate_pipelines.py
    already wrote into results_dir, instead of a hand-maintained list — that
    hardcoded list had gone stale (missing qwen35/ministral3/olmo3 and every
    hybrid_* pipeline, and its graph_llama/mistral/qwen entries pointed at the
    vector_*_raw.csv files by copy-paste mistake).
    """
    specs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*_raw.csv"))):
        name = os.path.basename(path)[: -len("_raw.csv")]
        specs.append(PipelineSpec(name, path))
    return specs


# =========================
# RAGAS judge + embeddings
# =========================

def build_ragas_models():
    """
    Build the judge LLM + embeddings used by RAGAS.
    This is completely separate from your RAG pipelines.
    """
    judge_model_id = "mistralai/Mistral-7B-Instruct-v0.2"
    print(f"Loading RAGAS judge model: {judge_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(judge_model_id)
    model = AutoModelForCausalLM.from_pretrained(
        judge_model_id,
        torch_dtype="auto",
        device_map="auto",
    )

    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        # 128 caused every single judge call to fail (RagasOutputParserException):
        # ragas's structured JSON outputs (statement decomposition, verdict lists)
        # routinely exceed 128 tokens and were getting truncated mid-JSON. Verified
        # via a standalone single-sample diagnostic: same prompt scored correctly
        # once raised to 512.
        max_new_tokens=512,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        pad_token_id=tokenizer.eos_token_id,
        # Without this, HF returns prompt+completion concatenated; RAGAS's parser
        # then sees the few-shot examples/instructions ahead of the real answer
        # and grabs the wrong JSON fragment. raising max_new_tokens alone wasn't
        # enough — this was still 15/15 job failures until this was added too.
        return_full_text=False,
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)

    emb_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Loading RAGAS embedding model: {emb_model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=emb_model_name)

    return llm, embeddings


# =========================
# Data loading
# =========================

def load_pipeline_results(spec: PipelineSpec, limit: int | None = None) -> pd.DataFrame:
    if not os.path.exists(spec.csv_path):
        raise FileNotFoundError(f"Per-pipeline CSV not found: {spec.csv_path}")

    df = pd.read_csv(spec.csv_path)

    required = {"question", "gold_answer", "model_answer_clean", "contexts"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{spec.csv_path} is missing required columns {required}, has: {df.columns}"
        )

    if limit is not None:
        df = df.iloc[:limit].copy()

    # Normalize columns to what RAGAS needs
    df = df[["question", "gold_answer", "model_answer_clean", "contexts"]].copy()
    df.rename(columns={"gold_answer": "ground_truth", "model_answer_clean": "answer"}, inplace=True)

    # Convert serialized contexts ("text1 ||| text2") to list[str]
    def split_contexts(val: Any) -> List[str]:
        if not isinstance(val, str) or not val.strip():
            return []
        parts = [p.strip() for p in val.split("|||") if p.strip()]
        return parts

    df["contexts"] = df["contexts"].apply(split_contexts)
    return df


# =========================
# RAGAS evaluation for one pipeline
# =========================

def evaluate_pipeline_with_ragas(
    spec: PipelineSpec,
    llm,
    embeddings,
    limit: int,
) -> Dict[str, float]:
    """
    For a given pipeline:
      - load its per-question CSV
      - build a RAGAS Dataset
      - run faithfulness / answer_relevancy / context_recall
    """
    print(f"\n→ Loading results for {spec.name} from {spec.csv_path}")
    df = load_pipeline_results(spec, limit=limit)
    print(f"Using {len(df)} samples for {spec.name}")

    # RAGAS expects: question, answer, contexts, ground_truth
    samples: List[Dict[str, Any]] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=spec.name):
        samples.append(
            {
                "question": row["question"],
                "answer": row["answer"],
                "contexts": row["contexts"],
                "ground_truth": row["ground_truth"],
            }
        )

    dataset = Dataset.from_list(samples)

    print(f"Running RAGAS metrics for {spec.name} ...")
    # max_workers=1: the judge is one local HF pipeline that can only generate
    # one sequence at a time, so ragas's default 16-way concurrency just queues
    # jobs behind each other until they blow past the default 180s timeout
    # (every job failed with TimeoutError before this fix — verified on a
    # 5-question smoke run). timeout raised accordingly since local generation
    # is slower per call than an API judge.
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, timeout=600),
    )

    # result[metric] is List[float] (one score per sample, NaN for samples whose
    # job raised — e.g. RagasOutputParserException when the local judge's output
    # doesn't match the expected structured format) as of ragas 0.3.9, not the
    # scalar aggregate this script originally assumed — nanmean recovers a
    # pipeline-level score while skipping failed samples.
    scores = {
        "pipeline": spec.name,
        "faithfulness": float(np.nanmean(result["faithfulness"])),
        "answer_relevancy": float(np.nanmean(result["answer_relevancy"])),
        "context_recall": float(np.nanmean(result["context_recall"])),
    }
    return scores


# =========================
# Main
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="Run RAGAS-light metrics over evaluate_pipelines output")
    parser.add_argument(
        "--results-dir", default=RESULTS_DIR,
        help=f"Directory holding {{pipeline}}_raw.csv (from evaluate_pipelines.py) — RAGAS scores are "
             f"written back into it as ragas_metrics_light.csv (default: {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--n-questions", type=int, default=N_QUESTIONS,
        help=f"Questions per pipeline to run through RAGAS (default: {N_QUESTIONS}).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    pipelines = discover_pipelines(results_dir)
    if not pipelines:
        raise FileNotFoundError(f"No *_raw.csv files found in {results_dir} — run evaluate_pipelines first.")

    llm, embeddings = build_ragas_models()

    all_scores: List[Dict[str, Any]] = []
    for spec in tqdm(pipelines, desc="Pipelines (RAGAS)"):
        scores = evaluate_pipeline_with_ragas(
            spec,
            llm=llm,
            embeddings=embeddings,
            limit=args.n_questions,
        )
        all_scores.append(scores)

    df_scores = pd.DataFrame(all_scores)
    df_scores = df_scores[["pipeline", "faithfulness", "answer_relevancy", "context_recall"]]

    out_path = os.path.join(results_dir, "ragas_metrics_light.csv")
    df_scores.to_csv(out_path, index=False)

    print("\n=== RAGAS metrics (light) across pipelines ===")
    print(df_scores.to_string(index=False))
    print(f"\nSaved RAGAS scores to {out_path}")


if __name__ == "__main__":
    main()

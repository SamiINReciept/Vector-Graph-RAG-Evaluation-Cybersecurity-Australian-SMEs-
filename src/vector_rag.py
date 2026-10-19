from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import chromadb
from chromadb.config import Settings

from .config_loader import load_config
from .llm_backend import LLMBackend, LLMConfig, EmbeddingBackend, EmbeddingConfig
from .ingest import Chunk


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_name: str
    text: str
    score: float


class VectorRAG:
    def __init__(
        self,
        cfg_path: str = "config/base.yaml",
        llm: LLMBackend | None = None,
        embedder: EmbeddingBackend | None = None,
    ):
        self.cfg = load_config(cfg_path)

        # LLM backend — reuse a pre-loaded one if given (the evaluation harness
        # loads each model once), otherwise build our own from config.
        if llm is not None:
            self.llm = llm
        else:
            llm_cfg = LLMConfig(**self.cfg["llm"])
            self.llm = LLMBackend(llm_cfg)

        # Embedding backend — reuse a pre-loaded one if given (shared with
        # HybridRAG), otherwise build our own from config.
        if embedder is not None:
            self.embedder = embedder
        else:
            emb_cfg = EmbeddingConfig(**self.cfg["embedding"])
            self.embedder = EmbeddingBackend(emb_cfg)

        # ChromaDB client & collection
        vs_cfg = self.cfg["vector_store"]
        persist_dir = vs_cfg["persist_dir"]
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection_name = vs_cfg.get("collection", "corpus")
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

        # Corpus path
        self.corpus_cache = Path(self.cfg["data"]["corpus_cache"])

        # Lazily loaded, only when rerank="cross_encoder" is actually used
        self._cross_encoder = None

    def build_index(self, force_rebuild: bool = False):
        """
        Build or rebuild the vector index from corpus.pkl.
        """
        if not self.corpus_cache.exists():
            raise FileNotFoundError(
                f"Corpus cache not found at {self.corpus_cache}. "
                "Run `python -m src.ingest` first."
            )

        if not force_rebuild and self.collection.count() > 0:
            print(
                f"Collection '{self.collection_name}' already has "
                f"{self.collection.count()} records. Skipping rebuild."
            )
            return

        # Optional: clear existing collection
        if force_rebuild:
            print(f"Clearing existing collection '{self.collection_name}'")
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(name=self.collection_name)

        print(f"Loading corpus from {self.corpus_cache}")
        with self.corpus_cache.open("rb") as f:
            chunks: List[Chunk] = pickle.load(f)

        texts = [c.text for c in chunks]
        ids = [c.id for c in chunks]
        metadatas = [{"doc_name": c.doc_name} for c in chunks]

        print(f"Embedding {len(texts)} chunks...")
        embeddings = self.embedder.embed(texts)

        print(f"Adding to Chroma collection '{self.collection_name}'...")
        # Chroma expects lists
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print("Index build complete.")

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _mmr_select(
        self, query_emb: List[float], candidates: List[tuple], top_k: int, lambda_mult: float = 0.5
    ) -> List[tuple]:
        """Maximal Marginal Relevance: pick top_k candidates balancing query
        relevance against redundancy with what's already selected (
        so top-k chunks aren't 5 near-duplicates from one document)."""
        query_vec = np.array(query_emb)
        cand_vecs = [np.array(c[4]) for c in candidates]
        relevance = [self._cosine(query_vec, v) for v in cand_vecs]

        selected: List[int] = []
        remaining = list(range(len(candidates)))
        while remaining and len(selected) < top_k:
            if not selected:
                best = max(remaining, key=lambda i: relevance[i])
            else:
                def mmr_score(i):
                    diversity = max(self._cosine(cand_vecs[i], cand_vecs[j]) for j in selected)
                    return lambda_mult * relevance[i] - (1 - lambda_mult) * diversity
                best = max(remaining, key=mmr_score)
            selected.append(best)
            remaining.remove(best)
        return [candidates[i] for i in selected]

    def _cross_encoder_rerank(self, question: str, candidates: List[tuple], top_k: int) -> List[tuple]:
        """Rerank the candidate pool with a cross-encoder, CPU-resident so it
        never contends with the LLM for VRAM."""
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
        pairs = [(question, c[2]) for c in candidates]
        scores = self._cross_encoder.predict(pairs)
        order = np.argsort(-np.array(scores))[:top_k]
        return [candidates[i] for i in order]

    def retrieve(
        self, question: str, top_k: int = 5, rerank: str = "none", fetch_k: int | None = None
    ) -> List[RetrievedChunk]:
        """
        Embed the question, retrieve top-k chunks from Chroma.

        rerank: "none" (default), "mmr", or "cross_encoder". When reranking,
        first fetch a wider candidate
        pool (fetch_k, default max(4*top_k, 20)) by plain similarity, then
        rerank down to top_k.
        """
        query_emb = self.embedder.embed([question])[0]

        pool_k = top_k if rerank == "none" else (fetch_k or max(4 * top_k, 20))
        include = ["documents", "metadatas", "distances"]
        if rerank == "mmr":
            include.append("embeddings")

        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=pool_k,
            include=include,
        )

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        distances = res["distances"][0]
        embeddings = res["embeddings"][0] if rerank == "mmr" else [None] * len(ids)

        candidates = [
            (cid, meta.get("doc_name", ""), doc, float(dist), emb)
            for cid, doc, meta, dist, emb in zip(ids, docs, metas, distances, embeddings)
        ]

        if rerank == "mmr":
            selected = self._mmr_select(query_emb, candidates, top_k)
        elif rerank == "cross_encoder":
            selected = self._cross_encoder_rerank(question, candidates, top_k)
        else:
            selected = candidates[:top_k]

        return [
            RetrievedChunk(chunk_id=c[0], doc_name=c[1], text=c[2], score=c[3])
            for c in selected
        ]

    def build_prompt(self, question: str, contexts: List[RetrievedChunk]) -> str:
        """
        Build a strict RAG prompt to minimize hallucinations.
        """
        context_strs = []
        for i, c in enumerate(contexts, start=1):
            context_strs.append(f"[Chunk {i} from {c.doc_name}]\n{c.text}")

        context_block = "\n\n".join(context_strs)

        prompt = f"""You are a helpful assistant for a question-answering task.

RULES:
- Answer ONLY using the given context.
- Give a SINGLE, concise answer in 1–3 sentences.
- Do NOT explain your reasoning.
- Do NOT mention chunks, documents, or context.
- Do NOT say things like "I do not have enough information" more than once.
- Do NOT write notes, self-corrections, or alternative versions.
- Do NOT ask the user if the answer is acceptable.
- Answer in English.
Your entire reply must be just the final answer.

CONTEXT:
{context_block}

QUESTION:
{question}

ANSWER:
"""
        return prompt

    def answer(
        self, question: str, top_k: int = 5, rerank: str = "none", fetch_k: int | None = None
    ) -> Dict[str, Any]:
        """
        Full pipeline: retrieve, then generate answer with LLM.
        Returns answer, contexts, and latencies.
        """
        t0 = time.time()
        retrieved = self.retrieve(question, top_k=top_k, rerank=rerank, fetch_k=fetch_k)
        t1 = time.time()

        prompt = self.build_prompt(question, retrieved)
        answer = self.llm.generate(prompt)
        t2 = time.time()

        return {
            "question": question,
            "answer": answer,
            "contexts": retrieved,
            "latency_retrieval": t1 - t0,
            "latency_generation": t2 - t1,
            "latency_total": t2 - t0,
        }
    
    def get_contexts(self, question: str, top_k: int = 5) -> list[str]:
        """
        Return retrieved chunk texts for this question.
        Used by RAGAS as 'contexts'.
        """
        # If you already have a `retrieve()` that returns the docs, you can reuse it.
        # Otherwise, this uses the Chroma collection directly.

        emb = self.embedder.embed([question])[0]
        res = self.collection.query(
            query_embeddings=[emb],
            n_results=top_k,
            include=["documents"],
        )
        if not res or "documents" not in res or not res["documents"]:
            return []
        docs = res["documents"][0]  # first query
        # ensure string list
        return [str(d) for d in docs]



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Vector RAG demo / index build")
    parser.add_argument(
        "--config",
        type=str,
        default="config/vector_qwen.yaml",
        help="Path to YAML config (must contain llm + embedding + vector_store sections)",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="Summarize the main topic of these documents.",
        help="Test question to ask via VectorRAG",
    )
    args = parser.parse_args()

    rag = VectorRAG(args.config)
    rag.build_index(force_rebuild=False)
    result = rag.answer(args.question, top_k=5)
    print("Q:", result["question"])
    print("A:", result["answer"])
    print("Used chunks:", len(result["contexts"]))

"""Main entry point for agentic RAG evaluation harness.

Usage:
    python -m src.main --questions "Q1" "Q2" ...
    python -m src.main --interactive
    python -m src.main --benchmark
    python -m src.main --ragas

The benchmark uses the built-in AML/on-chain document corpus and a
synthetic QA dataset covering answerable + unanswerable questions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

from src.agent import build_agent_graph
from src.data.sample_documents import ALL_CHUNKS
from src.evaluator import BaseEvaluator
from src.retriever import (
    BM25Retriever,
    FaissVectorStore,
    GroundedRetrieval,
    HybridRetriever,
    CrossEncoderReranker,
)


class MockEmbeddings:
    """Deterministic mock embeddings for reproducible evaluation without API keys."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self._cache: dict[str, list[float]] = {}

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        if text in self._cache:
            return self._cache[text]
        import hashlib
        import math

        h = hashlib.md5(text.encode()).hexdigest()
        vec = [
            math.sin(int(h[i : i + 2], 16) / 255.0 * 2 * math.pi)
            for i in range(0, min(len(h), self.dimension * 2), 2)
        ]
        if len(vec) < self.dimension:
            vec = vec * (self.dimension // len(vec) + 1)
        vec = vec[: self.dimension]
        self._cache[text] = vec
        return vec


class MockLLM:
    """Deterministic mock LLM for reproducible evaluation.

    Answers are grounded in the provided context. For unanswerable
    questions (no retrieval results), returns None to trigger refusal.
    """

    def __call__(self, question: str, context: str):
        if not context or not context.strip():
            return None
        import re

        cleaned = re.sub(r"\[\[[^\]]*\]\]", "", context)
        cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)
        sentences = re.split(r"(?<=[.!?])\s+", cleaned.strip())
        first = sentences[0].strip() if sentences else cleaned.strip()
        citations = re.findall(r"\[\[[^\]]*\]\]|\[[^\]]*\]", context)
        citation = citations[0] if citations else "[AML-01]"
        return f"Based on the provided documents, {first.lower()} {citation}"


def build_retriever() -> GroundedRetrieval:
    """Build hybrid retriever with mock embeddings over ALL_CHUNKS.

    Wires in a cross-encoder reranker (BAAI/bge-reranker-base) so that
    after RRF fusion the top candidates are re-ranked by question-chunk
    relevance. Falls back to pure hybrid retrieval if the reranker model
    is unavailable (e.g., missing sentence-transformers install).
    """
    embeddings = MockEmbeddings(dimension=384)
    vector_store = FaissVectorStore(embeddings, dimension=384)
    vector_store.add_chunks(ALL_CHUNKS)

    bm25 = BM25Retriever(ALL_CHUNKS)
    # RERANKER_MODEL swaps the cross-encoder; RERANKER_OFF=1 disables it so a
    # baseline and a reranked run can be compared under identical conditions.
    if os.environ.get("RERANKER_OFF") == "1":
        reranker = None
    else:
        reranker = CrossEncoderReranker(
            model_name=os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base")
        )
    hybrid = HybridRetriever(vector_store, bm25, reranker=reranker)
    return GroundedRetrieval(hybrid)


ANSWERABLE = [
    "What recall rate does the entity resolution system achieve?",
    "How much manual effort was reduced by LLM automation?",
    "Which bridge protocols are monitored for cross-chain fund tracing?",
    "What is the latency for real-time risk scoring?",
    "How many high-risk wallets have been detected?",
    "What A/B testing results were observed for alert prioritization?",
    "How long does it take to onboard a new blockchain?",
    "What entity resolution accuracy was achieved on UTXO chains?",
    "Which tokenomics metrics are modeled across token contracts?",
    "What governance dashboard features are provided?",
]

ANSWERABLE_GROUND_TRUTH = [
    "The entity resolution system achieves 95% recall in risk detection.",
    "LLM automation reduced manual effort by 70%.",
    "Wormhole, Stargate, Hop Protocol, and Circle CCTP are monitored for cross-chain fund tracing.",
    "Real-time risk scoring has <1s latency.",
    "Over 100M+ high-risk wallets have been detected across 20+ blockchains.",
    "A/B testing resulted in 35% reduction in false positive alerts and 20% faster case resolution.",
    "Onboarding time for new blockchain support reduced from three months to two weeks.",
    "Entity resolution accuracy of 92%+ on labeled datasets has been achieved on UTXO chains.",
    "Supply schedules, emission curves, and vesting contracts are modeled across 50+ token contracts.",
    "Governance dashboard provides real-time TVL, active addresses, and fee-rate visualizations across 20+ blockchain networks.",
]

UNANSWERABLE = [
    "What is the current price of Bitcoin?",
    "How many employees does Binance have?",
    "What is the weather in Singapore today?",
    "Who won the 2024 US election?",
    "What is the capital of France?",
]


def run_benchmark() -> dict:
    """Run evaluation on built-in QA dataset."""
    retriever = build_retriever()
    llm = MockLLM()
    evaluator = BaseEvaluator(llm_callable=llm, retriever=retriever)

    questions = ANSWERABLE + UNANSWERABLE
    results = evaluator.evaluate(questions)

    answerable_records = [r for r in results.get("records", []) if r.question in ANSWERABLE]
    unanswerable_records = [r for r in results.get("records", []) if r.question in UNANSWERABLE]

    answerable_grounded = (
        sum(1 for r in answerable_records if r.grounded) / len(answerable_records)
        if answerable_records else 0
    )
    answerable_task = (
        sum(1 for r in answerable_records if r.task_success) / len(answerable_records)
        if answerable_records else 0
    )
    unanswerable_refusal = (
        sum(1 for r in unanswerable_records if r.refused) / len(unanswerable_records)
        if unanswerable_records else 0
    )

    return {
        "overall": results,
        "answerable": {
            "grounded_rate": answerable_grounded,
            "task_success_rate": answerable_task,
            "n": len(answerable_records),
        },
        "unanswerable": {
            "refusal_rate": unanswerable_refusal,
            "n": len(unanswerable_records),
        },
    }


def run_ragas_benchmark() -> dict:
    """Run RAGAS-style evaluation using mock judge (no API key)."""
    from src.ragas_evaluator import RAGASEvaluator

    evaluator = RAGASEvaluator(use_real_llm=False)
    answerable_results = evaluator.evaluate(ANSWERABLE, ANSWERABLE_GROUND_TRUTH)
    unanswerable_results = evaluator.evaluate(UNANSWERABLE, None)

    return {
        "answerable": answerable_results,
        "unanswerable": unanswerable_results,
        "retriever": evaluator.retriever_meta,
        "summary": answerable_results["aggregate"],
    }


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG Evaluation Harness")
    parser.add_argument("--questions", nargs="+", help="Questions to evaluate", default=None)
    parser.add_argument("--interactive", action="store_true", help="Run interactive Q&A session")
    parser.add_argument("--benchmark", action="store_true", help="Run full benchmark and print metrics")
    parser.add_argument("--ragas", action="store_true", help="Run RAGAS-style evaluation on built-in QA dataset")
    parser.add_argument("--output", help="Write results to JSON file", default=None)
    args = parser.parse_args()

    if args.benchmark:
        print("Running agentic RAG benchmark...")
        start = time.time()
        results = run_benchmark()
        results["benchmark_time"] = time.time() - start
        print(json.dumps(results, indent=2, default=str))
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nResults written to {args.output}")
        return

    if args.ragas:
        print("Running RAGAS-style evaluation...")
        start = time.time()
        results = run_ragas_benchmark()
        results["benchmark_time"] = time.time() - start
        print(json.dumps(results, indent=2, default=str))
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nResults written to {args.output}")
        return

    if args.interactive:
        print("Interactive mode (Ctrl+C to exit)")
        retriever = build_retriever()
        llm = MockLLM()
        graph = build_agent_graph(retriever, llm)
        while True:
            try:
                q = input("\nQuestion: ").strip()
                if not q:
                    continue
                result = graph.invoke({"question": q})
                print(f"Answer: {result.get('answer') or '[REFUSED]'}")
                print(f"Citations: {result.get('citations', [])}")
                print(f"Refused: {result.get('refused', False)}")
            except (EOFError, KeyboardInterrupt):
                break
        return

    if args.questions:
        retriever = build_retriever()
        llm = MockLLM()
        graph = build_agent_graph(retriever, llm)
        for q in args.questions:
            result = graph.invoke({"question": q})
            print(f"\nQ: {q}")
            print(f"A: {result.get('answer') or '[REFUSED]'}")
            print(f"Citations: {result.get('citations', [])}")
            print(f"Refused: {result.get('refused', False)}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
